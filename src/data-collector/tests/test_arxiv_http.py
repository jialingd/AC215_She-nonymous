# Tests ingestion.sources.arxiv.Client, the HTTP client of the nightly arXiv collector: urlopen is replaced by a
# fake arXiv API that returns hand-built Atom feeds (same shape as export.arxiv.org/api/query) or HTTP / network
# errors. No network and no waiting: time.sleep is recorded instead of slept, so the tests also check the pauses
# (arXiv asks for >= 3 s between requests and for a long back-off on 429).
# Run only this file: just test -k test_arxiv_http   (no Docker: just test-local -k test_arxiv_http)
"""arXiv API client: request pacing, retries, paging a day over HTTP (no network)."""
import email.message
import email.utils
import io
from datetime import date, datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from ingestion.sources import arxiv

CATS = ("cs.AI", "cs.LG")
DAY = date(2026, 9, 2)


def entry(pid, published="2026-09-02T08:00:00Z", cats=("cs.LG",)):
    c = "".join(f'<category term="{t}"/>' for t in cats)
    return (f"<entry><id>http://arxiv.org/abs/{pid}v1</id><published>{published}</published>"
            f"<updated>{published}</updated><title>Paper {pid}</title><summary>Abstract text.</summary>"
            f'<author><name>Ada</name></author><arxiv:primary_category term="{cats[0]}"/>{c}</entry>')


def feed(total, start, entries):
    return ('<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom" '
            'xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/">'
            f"<opensearch:totalResults>{total}</opensearch:totalResults>"
            f"<opensearch:startIndex>{start}</opensearch:startIndex>{''.join(entries)}</feed>").encode()


class Body:
    def __init__(self, data):
        self.data = data

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(code, retry_after=None):
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return HTTPError(arxiv.API_URL, code, "error", headers, io.BytesIO(b""))


class FakeArxiv:
    """urlopen stand-in: answers the n-th request with the n-th item of `answers` (bytes, or an exception to raise);
    a callable gets the query parameters instead. Records requests and sleeps; the clock only moves when the code
    sleeps, so pauses are exact."""

    def __init__(self, monkeypatch, answers):
        self.answers, self.requests, self.sleeps, self.now = answers, [], [], 1000.0
        monkeypatch.setattr(arxiv, "urlopen", self.urlopen)
        monkeypatch.setattr(arxiv.time, "sleep", self.sleep)
        monkeypatch.setattr(arxiv.time, "monotonic", lambda: self.now)

    def sleep(self, seconds):
        self.sleeps.append(round(seconds, 3))
        self.now += seconds

    def urlopen(self, request, timeout=None):
        q = {k: v[0] for k, v in parse_qs(urlsplit(request.full_url).query).items()}
        self.requests.append({"query": q, "timeout": timeout, "agent": request.get_header("User-agent")})
        a = self.answers(q) if callable(self.answers) else self.answers[len(self.requests) - 1]
        if isinstance(a, Exception):
            raise a
        return Body(a)


def test_fetch_sends_the_query_and_returns_the_body(monkeypatch):
    api = FakeArxiv(monkeypatch, [b"<feed/>"])
    client = arxiv.Client(delay=5, timeout=30)
    assert client.fetch(arxiv.query_for(DAY, CATS), offset=200, page_size=100) == b"<feed/>"
    assert api.requests[0]["query"] == {
        "search_query": "(cat:cs.AI OR cat:cs.LG) AND submittedDate:[202609020000 TO 202609022359]",
        "start": "200", "max_results": "100", "sortBy": "submittedDate", "sortOrder": "ascending"}
    assert api.requests[0]["timeout"] == 30 and "ResearchPulse" in api.requests[0]["agent"]
    assert client.requests == 1


# arXiv's terms: at most one request every 3 seconds. A smaller configured delay is raised to 3.2 s.
def test_requests_are_spaced_by_the_delay(monkeypatch):
    api = FakeArxiv(monkeypatch, [b"a", b"b", b"c"])
    client = arxiv.Client(delay=0.5)
    assert client.delay == 3.2
    for _ in range(3):
        client.fetch("q", 0, 10)
    assert api.sleeps == [0.0, 3.2, 3.2]  # nothing before the first request, the full delay before the next ones


# 429: wait at least a minute, doubling per attempt, or as long as Retry-After says if that is longer; 5xx: 15 s.
def test_rate_limit_and_server_errors_back_off_then_succeed(monkeypatch):
    api = FakeArxiv(monkeypatch, [http_error(429, retry_after=300), http_error(503), http_error(429), b"ok"])
    assert arxiv.Client(delay=5, retries=3).fetch("q", 0, 10) == b"ok"
    assert len(api.requests) == 4
    pauses = [s for s in api.sleeps if s >= 15]
    assert pauses == [300, 30, 240]  # Retry-After 300 > 60; 15 x 2; 60 x 4


def test_retry_after_as_a_date_or_garbage(monkeypatch):
    in_2_min = email.utils.format_datetime(datetime.now(timezone.utc) + timedelta(seconds=120))
    api = FakeArxiv(monkeypatch, [http_error(503, retry_after=in_2_min), http_error(503, retry_after="soon"), b"ok"])
    assert arxiv.Client(delay=5).fetch("q", 0, 10) == b"ok"
    pauses = [s for s in api.sleeps if s >= 15]
    assert 110 <= pauses[0] <= 120 and pauses[1] == 30  # the date is honoured; garbage falls back to the back-off


def test_gives_up_after_the_last_retry(monkeypatch):
    api = FakeArxiv(monkeypatch, [http_error(503)] * 3)
    with pytest.raises(HTTPError):
        arxiv.Client(delay=5, retries=2).fetch("q", 0, 10)
    assert len(api.requests) == 3  # the first try + 2 retries


def test_other_http_errors_are_not_retried(monkeypatch):
    api = FakeArxiv(monkeypatch, [http_error(400), b"never"])
    with pytest.raises(HTTPError) as e:
        arxiv.Client(delay=5).fetch("q", 0, 10)
    assert e.value.code == 400 and len(api.requests) == 1


def test_network_errors_are_retried_then_raised(monkeypatch):
    api = FakeArxiv(monkeypatch, [URLError("reset"), TimeoutError("slow"), b"ok"])
    assert arxiv.Client(delay=5, retries=2).fetch("q", 0, 10) == b"ok"
    assert [s for s in api.sleeps if s >= 15] == [15, 30]
    FakeArxiv(monkeypatch, [URLError("reset")] * 2)
    with pytest.raises(URLError):
        arxiv.Client(delay=5, retries=1).fetch("q", 0, 10)


# The collector on the real client: a day of 5 papers in pages of 2 is fetched with start=0, 2, 4 and marked done.
def test_collect_pages_a_day_over_http(tmp_path, monkeypatch):
    papers = [entry(f"2609.0000{i}", cats=CATS if i % 2 else ("cs.LG", "stat.ML")) for i in range(1, 6)]

    def answer(q):
        start, size = int(q["start"]), int(q["max_results"])
        return feed(len(papers), start, papers[start:start + size])

    api = FakeArxiv(monkeypatch, answer)
    arxiv.mark_done([d.isoformat() for d in arxiv.target_days(date(2023, 9, 1), date(2026, 9, 1), set())], tmp_path)
    cfg = {"start_date": "2023-09-01", "window_end_days_ago": 30, "page_size": 2, "delay_seconds": 5}
    records = list(arxiv.collect(cfg, today=DAY + timedelta(days=30), root=tmp_path))
    assert [r["id"] for r in records] == [f"2609.0000{i}" for i in range(1, 6)]
    assert [r["query"]["start"] for r in api.requests] == ["0", "2", "4"]
    assert DAY.isoformat() in arxiv.load_done(tmp_path)


# The API answering with a different day's paper is a failed day: nothing is kept and the day stays open.
def test_collect_over_http_does_not_mark_a_bad_day_done(tmp_path, monkeypatch):
    FakeArxiv(monkeypatch, lambda q: feed(1, 0, [entry("2609.00001", published="2026-09-03T00:00:00Z")]))
    arxiv.mark_done([d.isoformat() for d in arxiv.target_days(date(2023, 9, 1), date(2026, 9, 1), set())], tmp_path)
    cfg = {"start_date": "2023-09-01", "window_end_days_ago": 30}
    assert list(arxiv.collect(cfg, today=DAY + timedelta(days=30), root=tmp_path)) == []
    assert DAY.isoformat() not in arxiv.load_done(tmp_path)
