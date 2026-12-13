# Tests the HTTP side of ingestion.sources.hackernews: urllib.request.urlopen is replaced by a fake that answers
# like the two APIs the collector calls, with hand-built responses of the same shape: Algolia's HN search
# (hn.algolia.com/api/v1/search_by_date -> {"hits": [...], "nbHits": n}) and the arXiv API (an Atom feed with the
# categories of linked papers). No network and no waiting (time.sleep is recorded instead of slept).
# Run only this file: just test -k test_hackernews_http   (no Docker: just test-local -k test_hackernews_http)
"""Hacker News collector: HTTP helper, Algolia range queries, arXiv category lookup (no network)."""
import json
import urllib.parse
import urllib.request

import pytest

from ingestion.sources import hackernews as hn


class Body:
    def __init__(self, data):
        self.data = data if isinstance(data, bytes) else json.dumps(data).encode()

    def read(self):
        return self.data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeWeb:
    """urlopen stand-in: `answer(url, query)` returns bytes / a JSON-able object, or raises."""

    def __init__(self, monkeypatch, answer):
        self.answer, self.requests, self.sleeps = answer, [], []
        monkeypatch.setattr(urllib.request, "urlopen", self.urlopen)
        monkeypatch.setattr(hn.time, "sleep", self.sleeps.append)

    def urlopen(self, req, timeout=None):
        parts = urllib.parse.urlsplit(req.full_url)
        query = {k: v[0] for k, v in urllib.parse.parse_qs(parts.query).items()}
        self.requests.append({"url": f"{parts.scheme}://{parts.netloc}{parts.path}", "query": query,
                              "agent": req.get_header("User-agent")})
        return Body(self.answer(self.requests[-1]["url"], query))


def story(i, points=10, created=1_790_000_000):
    """One Algolia hit, with the fields the collector reads."""
    return {"objectID": str(i), "title": f"Story {i}", "url": f"https://example.com/{i}", "author": f"user{i}",
            "points": points, "num_comments": 3, "created_at_i": created + i, "_tags": ["story", f"author_user{i}"]}


def test_get_sends_the_parameters_and_a_user_agent(monkeypatch):
    web = FakeWeb(monkeypatch, lambda url, q: {"hits": []})
    assert hn._get_json(hn.HN_SEARCH, {"tags": "story", "page": 0}) == {"hits": []}
    assert web.requests == [{"url": hn.HN_SEARCH, "query": {"tags": "story", "page": "0"},
                             "agent": "researchpulse/0.5 (AC215 course project)"}]


def test_get_retries_with_a_growing_pause_then_succeeds(monkeypatch):
    def flaky(url, q):
        if len(web.requests) < 3:
            raise OSError("connection reset")
        return b"ok"
    web = FakeWeb(monkeypatch, flaky)
    assert hn._get("https://hn.algolia.com/x") == b"ok"
    assert len(web.requests) == 3 and web.sleeps == [2, 4]


def test_get_reports_an_unreachable_api_after_three_tries(monkeypatch):
    def down(url, q):
        raise OSError("no route")
    web = FakeWeb(monkeypatch, down)
    with pytest.raises(RuntimeError, match="API unreachable: https://hn.algolia.com/x"):
        hn._get("https://hn.algolia.com/x")
    assert len(web.requests) == 3


# One time range = one Algolia query for stories with enough points, filtered by created_at_i.
def test_fetch_range_asks_for_stories_in_the_range(monkeypatch):
    web = FakeWeb(monkeypatch, lambda url, q: {"hits": [story(1), story(2)], "nbHits": 2})
    hits = hn._fetch_range(1_790_000_000, 1_790_086_400, min_points=2)
    assert [h["objectID"] for h in hits] == ["1", "2"]
    assert web.requests[0]["query"] == {
        "tags": "story", "hitsPerPage": "1000", "page": "0",
        "numericFilters": "created_at_i>=1790000000,created_at_i<1790086400,points>=2"}


# Algolia returns at most 1000 hits per query: a range with more is split in half until every part fits.
def test_fetch_range_splits_a_range_with_too_many_hits(monkeypatch):
    start, end = 1_790_000_000, 1_790_086_400
    mid = (start + end) // 2

    def answer(url, q):
        lo = int(q["numericFilters"].split(",")[0].split(">=")[1])
        hi = int(q["numericFilters"].split(",")[1].split("<")[1])
        if (lo, hi) == (start, end):
            return {"hits": [story(i) for i in range(5)], "nbHits": 1400}  # too many: this page is not used
        return {"hits": [story(1)] if lo == start else [story(2), story(3)], "nbHits": 700}

    web = FakeWeb(monkeypatch, answer)
    hits = hn._fetch_range(start, end, min_points=2)
    assert [h["objectID"] for h in hits] == ["1", "2", "3"]
    filters = [r["query"]["numericFilters"] for r in web.requests]
    assert filters == [f"created_at_i>={start},created_at_i<{end},points>=2",
                       f"created_at_i>={start},created_at_i<{mid},points>=2",
                       f"created_at_i>={mid},created_at_i<{end},points>=2"]


# A range of an hour or less is never split, even when Algolia reports more hits than it returns.
def test_fetch_range_does_not_split_below_an_hour(monkeypatch):
    web = FakeWeb(monkeypatch, lambda url, q: {"hits": [story(1)], "nbHits": 5000})
    assert len(hn._fetch_range(1_790_000_000, 1_790_003_600, min_points=2)) == 1
    assert len(web.requests) == 1


def arxiv_feed(papers):
    entries = "".join(
        f"<entry><id>http://arxiv.org/abs/{pid}v3</id>" + "".join(f'<category term="{c}"/>' for c in cats) + "</entry>"
        for pid, cats in papers.items())
    return f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'.encode()


# Stories that link an arXiv paper are kept or dropped by the paper's categories: looked up 100 ids per request,
# 3 seconds apart (arXiv's limit); the version suffix of the returned id is removed.
def test_arxiv_categories_in_batches_of_100(monkeypatch):
    ids = [f"2609.{i:05d}" for i in range(1, 131)]

    def answer(url, q):
        return arxiv_feed({pid: ["cs.LG", "stat.ML"] for pid in q["id_list"].split(",")})

    web = FakeWeb(monkeypatch, answer)
    cats = hn.arxiv_categories(ids)
    assert len(cats) == 130 and cats["2609.00001"] == ["cs.LG", "stat.ML"] and cats["2609.00130"] == ["cs.LG", "stat.ML"]
    assert [r["url"] for r in web.requests] == [hn.ARXIV_API, hn.ARXIV_API]
    assert [r["query"]["max_results"] for r in web.requests] == ["100", "30"]
    assert web.sleeps == [3, 3]


def test_arxiv_categories_of_nothing_makes_no_request(monkeypatch):
    web = FakeWeb(monkeypatch, lambda url, q: arxiv_feed({}))
    assert hn.arxiv_categories([]) == {} and web.requests == []
