# Tests ingestion.sources.huggingface at the HTTP boundary: urllib.request.urlopen is replaced by a fake server
# that answers by URL with canned responses in the shape of the live Hub API (/api/daily_papers, /api/papers/search,
# /api/models, /api/datasets: JSON bodies, `Link: <...>; rel="next"` pagination, 429 / 5xx / 404 errors). The
# responses are written by hand from the fields the collector reads; they are not recordings of live calls.
# No network, no sleeping (time.sleep is replaced), state under pytest's tmp_path.
# Run only this file: just test -k test_huggingface_http   (no Docker: just test-local -k test_huggingface_http)
"""Hugging Face collector: HTTP client (retries, pagination), daily papers, search, models / datasets (no network)."""
import datetime as dt
import email.message
import io
import json
import urllib.error
import urllib.parse
from datetime import date

import pytest

from ingestion.sources import huggingface as hf


class FakeResponse:
    def __init__(self, body, link=None):
        self._body = json.dumps(body).encode()
        self.headers = {"Link": link} if link else {}

    def read(self):
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def http_error(url, code, retry_after=None, body=b"nope"):
    headers = email.message.Message()
    if retry_after is not None:
        headers["Retry-After"] = str(retry_after)
    return urllib.error.HTTPError(url, code, "error", headers, io.BytesIO(body))


class FakeHub:
    """urlopen stand-in. `routes`: path -> handler(query dict, full url) returning a FakeResponse or raising.
    Records every request (url, headers) and every sleep."""

    def __init__(self, monkeypatch, routes):
        self.routes, self.requests, self.sleeps = routes, [], []
        monkeypatch.setattr(hf.urllib.request, "urlopen", self.urlopen)
        monkeypatch.setattr(hf.time, "sleep", self.sleeps.append)

    def urlopen(self, req, timeout=None):
        url = req.full_url
        parts = urllib.parse.urlsplit(url)
        self.requests.append({"url": url, "path": parts.path, "headers": dict(req.header_items()),
                              "query": {k: v[0] for k, v in urllib.parse.parse_qs(parts.query).items()}})
        return self.routes[parts.path](self.requests[-1]["query"], url)


def paper(arxiv_id, submitted, upvotes=3, **extra):
    """One /api/daily_papers item: the paper under `paper`, comment count on the outer item."""
    return {"paper": {"id": arxiv_id, "title": f"Paper {arxiv_id}", "summary": "We study things.",
                      "authors": [{"name": "Ada Lovelace"}, {"name": "Alan Turing"}], "upvotes": upvotes,
                      "submittedOnDailyAt": submitted, "ai_keywords": ["diffusion", "text"], **extra},
            "numComments": 2}


def iso(days_ago):
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago)
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


# ---------------------------------------------------------------------------------------------------- HTTP client
def test_get_page_parses_json_and_the_next_link(monkeypatch):
    nxt = "https://huggingface.co/api/models?cursor=abc"
    hub = FakeHub(monkeypatch, {"/api/models": lambda q, url: FakeResponse([{"id": "a/b"}], f'<{nxt}>; rel="next"')})
    data, next_url = hf._get_page(hf._build_url("/api/models", {"search": "state space model", "limit": 5}))
    assert data == [{"id": "a/b"}] and next_url == nxt
    assert hub.requests[0]["query"] == {"search": "state space model", "limit": "5"}  # url-encoded and decoded again
    assert hub.requests[0]["headers"]["User-agent"] == hf.USER_AGENT


def test_get_page_without_a_link_header_has_no_next_page(monkeypatch):
    FakeHub(monkeypatch, {"/api/models": lambda q, url: FakeResponse([])})
    assert hf._get_page(hf._build_url("/api/models")) == ([], None)


def test_token_is_sent_only_when_set(monkeypatch):
    hub = FakeHub(monkeypatch, {"/api/models": lambda q, url: FakeResponse([])})
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    hf._get_page(hf._build_url("/api/models"))
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    hf._get_page(hf._build_url("/api/models"))
    assert "Authorization" not in hub.requests[0]["headers"]
    assert hub.requests[1]["headers"]["Authorization"] == "Bearer hf_test"


# 429 waits as long as the Hub asks (Retry-After), 5xx backs off, then the same URL is tried again.
def test_rate_limit_and_server_errors_are_retried(monkeypatch):
    answers = [lambda url: (_ for _ in ()).throw(http_error(url, 429, retry_after=7)),
               lambda url: (_ for _ in ()).throw(http_error(url, 503)),
               lambda url: FakeResponse({"papers": []})]
    hub = FakeHub(monkeypatch, {"/api/daily_papers": lambda q, url: answers[len(hub.requests) - 1](url)})
    assert hf._get_json("/api/daily_papers", {"date": "2026-09-02"}) == {"papers": []}
    assert len(hub.requests) == 3 and hub.sleeps == [7, 4]  # Retry-After, then 2 x attempt number


def test_gives_up_after_three_failed_attempts(monkeypatch):
    def down(q, url):
        raise urllib.error.URLError("connection reset")
    hub = FakeHub(monkeypatch, {"/api/daily_papers": down})
    with pytest.raises(hf.HfApiError, match="failed after 3 attempts"):
        hf._get_json("/api/daily_papers", {"date": "2026-09-02"})
    assert len(hub.requests) == 3


# A 404 (or any other 4xx) is our mistake, not a hiccup: no retry, and the error names the URL and the status.
def test_client_errors_are_not_retried(monkeypatch):
    hub = FakeHub(monkeypatch, {"/api/daily_papers": lambda q, url: (_ for _ in ()).throw(http_error(url, 404))})
    with pytest.raises(hf.HfApiError, match="HTTP 404"):
        hf._get_json("/api/daily_papers", {"date": "2026-09-02"})
    assert len(hub.requests) == 1 and hub.sleeps == []


def test_rows_from_response_accepts_a_list_or_a_keyed_object():
    assert hf._rows_from_response([{"id": 1}], ("papers",)) == [{"id": 1}]
    assert hf._rows_from_response({"dailyPapers": [{"id": 2}]}, ("papers", "dailyPapers")) == [{"id": 2}]
    assert hf._rows_from_response({"error": "x"}, ("papers",)) == []
    assert hf._rows_from_response(None, ("papers",)) == []


# --------------------------------------------------------------------------------------------------- daily papers
# One day = pages p=0,1,... until a page is shorter than the page size; a paper repeated on the next page counts once.
def test_a_day_is_paged_until_a_short_page(monkeypatch):
    pages = {"0": [paper("2609.00001", "2026-09-02T00:10:00.000Z"), paper("2609.00002", "2026-09-02T00:11:00.000Z")],
             "1": [paper("2609.00002", "2026-09-02T00:11:00.000Z"), paper("2609.00003", "2026-09-02T00:12:00.000Z")],
             "2": [paper("2609.00004", "2026-09-02T00:13:00.000Z")]}
    hub = FakeHub(monkeypatch, {"/api/daily_papers": lambda q, url: FakeResponse(pages[q["p"]])})
    rows = hf._fetch_day_papers("2026-09-02", page_size=2, max_pages=5)
    assert [r["id"] for r in rows] == ["paper:2609.00001", "paper:2609.00002", "paper:2609.00003", "paper:2609.00004"]
    assert [r["query"] for r in hub.requests] == [{"date": "2026-09-02", "limit": "2", "p": str(p)} for p in range(3)]


def test_a_day_stops_at_max_pages(monkeypatch):
    full = [paper("2609.00001", "2026-09-02T00:10:00.000Z"), paper("2609.00002", "2026-09-02T00:11:00.000Z")]
    hub = FakeHub(monkeypatch, {"/api/daily_papers": lambda q, url: FakeResponse(full)})
    hf._fetch_day_papers("2026-09-02", page_size=2, max_pages=3)
    assert len(hub.requests) == 3


def test_paper_row_keeps_the_feed_day_authors_and_keywords():
    row = hf._paper_row(paper("2609.00001", "2026-09-02T00:10:00.000Z", upvotes=41, publishedAt="2026-08-20T00:00:00.000Z"))
    assert row == {
        "id": "paper:2609.00001", "kind": "paper", "title": "Paper 2609.00001", "text": "We study things.",
        "author": "Ada Lovelace, Alan Turing", "created_at": "2026-09-02T00:10:00.000Z",  # the feed day, not arXiv's
        "likes": 41, "downloads": 0, "tags": ["diffusion", "text"], "url": "https://huggingface.co/papers/2609.00001",
    }


def test_paper_row_falls_back_to_the_organization_and_handles_missing_fields():
    row = hf._paper_row({"paper": {"id": "2609.00009", "organization": {"name": "Some Lab"}, "ai_summary": "Short."}})
    assert row["author"] == "Some Lab" and row["text"] == "Short." and row["title"] == "" and row["likes"] == 0
    assert hf._paper_row({})["id"] is None and hf._paper_row({})["url"] is None


# Through the real client: the days missing from the state are fetched over HTTP and marked done.
def test_collect_daily_papers_over_http_marks_days_done(tmp_path, monkeypatch):
    hf.mark_done([d.isoformat() for d in hf.day_range(date(2023, 9, 1), date(2026, 9, 1))], tmp_path)
    feed = {"2026-09-02": [paper("2609.00002", "2026-09-02T00:00:00.000Z")], "2026-09-03": []}
    hub = FakeHub(monkeypatch, {"/api/daily_papers": lambda q, url: FakeResponse(feed[q["date"]])})
    cfg = {"kinds": ["paper"], "daily_papers": {"start_date": "2023-09-01", "window_end_days_ago": 30}}
    rows = list(hf.collect(cfg, today=date(2026, 10, 3), root=tmp_path))
    assert [r["id"] for r in rows] == ["paper:2609.00002"]
    assert [r["query"]["date"] for r in hub.requests] == ["2026-09-02", "2026-09-03"]
    assert {"2026-09-02", "2026-09-03"} <= hf.load_done(tmp_path)  # an empty day is done too


# /api/papers/search has no date parameter: results newer than the lag are dropped here, repeats across queries too.
def test_search_results_respect_the_lag_and_are_deduplicated(tmp_path, monkeypatch):
    hf.mark_done([d.isoformat() for d in hf.day_range(date(2023, 9, 1), date.today())], tmp_path)  # no day to fetch
    old, new = iso(45), iso(3)
    hits = {"mixture of experts": [paper("2501.00001", old), paper("2512.00002", new)],
            "state space model": [paper("2501.00001", old), {"id": "2502.00003", "title": "Flat hit", "publishedAt": old}]}
    hub = FakeHub(monkeypatch, {"/api/papers/search": lambda q, url: FakeResponse(hits[q["q"]])})
    cfg = {"kinds": ["paper"], "daily_papers": {"window_end_days_ago": 30, "search_limit": 20,
                                                "search_queries": ["mixture of experts", "state space model"]}}
    rows = list(hf.collect(cfg, root=tmp_path))
    assert [r["id"] for r in rows] == ["paper:2501.00001", "paper:2502.00003"]  # too new: dropped; repeat: once
    assert rows[1]["created_at"] == old                                         # search hits: arXiv date as fallback
    assert [r["query"] for r in hub.requests] == [{"q": "mixture of experts", "limit": "20"},
                                                  {"q": "state space model", "limit": "20"}]


# -------------------------------------------------------------------------------------------- models and datasets
def model(repo_id, days_ago, **extra):
    return {"id": repo_id, "createdAt": iso(days_ago), "likes": 5, "downloads": 120, "tags": ["safetensors"], **extra}


# Newest-first pages are followed through the Link header until an item is older than the window.
def test_models_are_paged_until_the_window_ends(monkeypatch):
    page2 = "https://huggingface.co/api/models?cursor=p2"
    page3 = "https://huggingface.co/api/models?cursor=p3"
    answers = {None: FakeResponse([model("org/new-1", 0.2), model("org/new-2", 0.5)], f'<{page2}>; rel="next"'),
               "p2": FakeResponse([model("org/new-3", 1.5), model("org/old-1", 3)], f'<{page3}>; rel="next"'),
               "p3": FakeResponse([model("org/old-2", 4)])}
    hub = FakeHub(monkeypatch, {"/api/models": lambda q, url: answers[q.get("cursor")]})
    items = list(hf._paged_newest("model", {"search": "mamba", "limit": 2}, {"window_days": 2}))
    assert [i["id"] for i in items] == ["org/new-1", "org/new-2", "org/new-3"]
    assert len(hub.requests) == 2  # the third page is never requested: page 2 already reached the window's end


def test_models_stop_at_max_pages_per_query(monkeypatch):
    more = 'https://huggingface.co/api/models?cursor=more'
    hub = FakeHub(monkeypatch, {"/api/models": lambda q, url: FakeResponse([model(f"org/m{len(hub.requests)}", 0.1)],
                                                                             f'<{more}>; rel="next"')})
    items = list(hf._paged_newest("model", {"filter": "text-generation"}, {"window_days": 2, "max_pages_per_query": 3}))
    assert len(items) == 3 and len(hub.requests) == 3


def test_artifact_row_for_a_model_and_a_dataset():
    m = hf._artifact_row("model", model("acme/tiny-llm", 0.1, pipeline_tag="text-generation", description="A small LLM.",
                                        cardData={"description": "A small LLM."}, shortDescription="Tiny."))
    assert m["id"] == "model:acme/tiny-llm" and m["author"] == "acme" and m["url"] == "https://huggingface.co/acme/tiny-llm"
    assert m["tags"] == ["safetensors", "text-generation"]  # the task tag joins the tags
    assert m["text"] == "A small LLM.\nTiny."                # the same description twice is kept once
    assert (m["likes"], m["downloads"]) == (5, 120)
    d = hf._artifact_row("dataset", {"id": "acme/bench", "author": "someone", "createdAt": iso(1)})
    assert d["url"] == "https://huggingface.co/datasets/acme/bench" and d["author"] == "someone" and d["text"] == ""
    assert hf._artifact_row("model", {})["id"] is None


# kinds: [model, dataset]: every search term and every tag is queried; a repo found twice is kept once.
def test_collect_models_and_datasets_by_search_and_tag(monkeypatch):
    by_query = {"mamba": [model("org/mamba-a", 0.3), model("org/mamba-b", 0.4)],
                "text-generation": [model("org/mamba-b", 0.4), model("org/other", 0.6), model("org/too-old", 9)]}
    datasets = {"mamba": [], "text-generation": [{"id": "org/data", "createdAt": iso(0.5), "description": "Rows."}]}
    hub = FakeHub(monkeypatch, {
        "/api/models": lambda q, url: FakeResponse(by_query[q.get("search") or q["filter"]]),
        "/api/datasets": lambda q, url: FakeResponse({"datasets": datasets[q.get("search") or q["filter"]]})})
    cfg = {"kinds": ["model", "dataset"],
           "artifacts": {"window_days": 2, "per_query_limit": 50, "search_queries": ["mamba"], "tags": ["text-generation"]}}
    rows = list(hf.collect(cfg))
    assert [r["id"] for r in rows] == ["model:org/mamba-a", "model:org/mamba-b", "model:org/other", "dataset:org/data"]
    assert hub.requests[0]["query"] == {"sort": "createdAt", "direction": "-1", "limit": "50", "search": "mamba"}
    assert [r["path"] for r in hub.requests] == ["/api/models"] * 2 + ["/api/datasets"] * 2


# ------------------------------------------------------------------------------------------------- history import
def test_record_from_backfill_row_matches_the_live_record_shape():
    live = hf._paper_row(paper("2609.00001", "2026-09-02T00:10:00.000Z", upvotes=41))
    backfill = hf.record_from_backfill_row({
        "arxiv_id": "2609.00001", "title": "Paper 2609.00001", "summary": "We study things.",
        "authors": ["Ada Lovelace", "Alan Turing"], "submitted_at": "2026-09-02T00:10:00.000Z", "upvotes": 41,
        "ai_keywords": ["diffusion", "text"]})
    assert backfill == live
    bare = hf.record_from_backfill_row({"organization": "Some Lab", "published_at": "2026-08-20T00:00:00.000Z"})
    assert bare["id"] is None and bare["author"] == "Some Lab" and bare["created_at"] == "2026-08-20T00:00:00.000Z"
