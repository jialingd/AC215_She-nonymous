# Tests the two endpoints of the "Hot right now" panel (api/hot.py): /api/hot serves trends/<sid>/hot.json, written
# by the trends stage (src/trend-scoring/trends/hot.py, tested there); /api/hot/hf-trending relays Hugging Face's
# own trending list. No network: the request to huggingface.co is replaced by a stand-in.
# Run only this file: just test -k test_hot_api   (no Docker: just test-local -k test_hot_api)
"""Discussion hot list endpoints: batch file per snapshot + a cached external list that must never break the page."""
import json

import pytest

from api import hot
from conftest import SID

HOT = {"version": "hot-v1", "asof": "2026-10-04", "window_days": 7, "n_topics": 3, "topics": [
    {"hot_topic_id": 2, "label": "coding agents / agents", "heat": 5.1, "hn_stories": 4, "hf_articles": 1,
     "vs_usual": 3.2, "stories": [], "articles": [], "further_reading": []},
    {"hot_topic_id": 0, "label": "chips / export", "heat": 2.0, "hn_stories": 2, "hf_articles": 0,
     "vs_usual": None, "stories": [], "articles": [], "further_reading": []},
]}
BLOG = {"communityBlogPosts": [
    {"title": "Small models on a phone", "url": "/blog/ada/small-models", "upvotes": 41, "upvotes7d": 12,
     "publishedAt": "2026-10-01T08:00:00.000Z", "authorsData": [{"name": "ada", "type": "user", "plan": "pro"}]},
    {"title": "Granite 5", "url": "/blog/ibm-granite/granite-5", "upvotes": 30, "publishedAt": "2026-10-02T08:00:00.000Z",
     "authorsData": [{"name": "ibm-granite", "type": "org", "plan": "enterprise"}]},
    {"title": "", "url": "/blog/x/untitled"},   # no title -> dropped
    {"title": "no link"},                        # no url -> dropped
]}


def write_hot(snapshot, payload=HOT):
    (snapshot / "trends" / SID / "hot.json").write_text(json.dumps(payload) if isinstance(payload, dict) else payload)


@pytest.fixture
def blog(monkeypatch):
    """Stand-in for the request to huggingface.co. blog["calls"] counts requests; blog["fail"] makes them raise."""
    state = {"calls": 0, "fail": False, "data": BLOG}

    def fetch():
        state["calls"] += 1
        if state["fail"]:
            raise TimeoutError("huggingface.co did not answer")
        return state["data"]

    monkeypatch.setattr(hot, "fetch_hf_blog", fetch)
    monkeypatch.delenv("HF_TRENDING_TTL", raising=False)
    return state


# ---------------------------------------------------------------- /api/hot
# A snapshot made before the hot list existed: 200 with an empty list, so the panel shows its empty state.
@pytest.mark.system
def test_hot_without_file_is_empty_not_an_error(client):
    r = client.get("/api/hot")
    assert r.status_code == 200
    body = r.json()
    assert body["available"] is False and body["topics"] == [] and body["snapshot_id"] == SID


@pytest.mark.system
def test_hot_serves_the_file_of_the_trends_snapshot(client, snapshot):
    write_hot(snapshot)
    body = client.get("/api/hot").json()
    assert body["available"] is True and body["snapshot_id"] == SID and body["asof"] == "2026-10-04"
    assert [t["label"] for t in body["topics"]] == ["coding agents / agents", "chips / export"]  # file order = heat order
    assert [t["hot_topic_id"] for t in client.get("/api/hot", params={"limit": 1}).json()["topics"]] == [2]
    assert client.get("/api/hot", params={"limit": 0}).status_code == 422


# The file is read once per snapshot; a missing file is looked for again only after a minute.
@pytest.mark.integration
def test_hot_file_is_cached_per_snapshot(client, snapshot):
    assert client.get("/api/hot").json()["available"] is False
    write_hot(snapshot)
    assert client.get("/api/hot").json()["available"] is False  # checked less than a minute ago
    hot._HOT["checked"] -= 61
    assert client.get("/api/hot").json()["available"] is True
    (snapshot / "trends" / SID / "hot.json").unlink()
    assert client.get("/api/hot").json()["available"] is True  # kept in memory for this snapshot


@pytest.mark.system
def test_hot_broken_file_is_treated_as_missing(client, snapshot):
    write_hot(snapshot, "{not json")
    assert client.get("/api/hot").json()["available"] is False


@pytest.mark.system
def test_hot_without_any_data_is_503(empty_client):
    assert empty_client.get("/api/hot").status_code == 503  # like /api/trends before the first pipeline run


# ---------------------------------------------------------------- /api/hot/hf-trending
@pytest.mark.system
def test_hf_trending_relays_the_list_in_its_order(client, blog):
    body = client.get("/api/hot/hf-trending").json()
    assert body["stale"] is False and body["fetched_at"].endswith("Z")
    assert [a["title"] for a in body["articles"]] == ["Small models on a phone", "Granite 5"]
    first, second = body["articles"]
    assert first == {"title": "Small models on a phone", "url": "https://huggingface.co/blog/ada/small-models",
                     "author": "ada", "author_type": "user", "author_plan": None, "upvotes": 41, "upvotes_7d": 12,
                     "published_at": "2026-10-01T08:00:00.000Z"}
    assert second["author_plan"] == "enterprise" and second["upvotes_7d"] == 0  # the plan is kept for organisations only
    assert len(client.get("/api/hot/hf-trending", params={"limit": 1}).json()["articles"]) == 1


# One request to huggingface.co per TTL, however many visitors open the tab.
@pytest.mark.integration
def test_hf_trending_is_cached(client, blog):
    for _ in range(3):
        client.get("/api/hot/hf-trending")
    assert blog["calls"] == 1


# huggingface.co down: the last list is served and marked stale; the next try is 5 minutes later, not per request.
@pytest.mark.integration
def test_hf_trending_serves_the_last_list_when_the_refresh_fails(client, blog):
    client.get("/api/hot/hf-trending")
    blog["fail"] = True
    hot._HF["at"] -= 3601  # the cached list is older than the TTL
    body = client.get("/api/hot/hf-trending").json()
    assert body["stale"] is True and len(body["articles"]) == 2 and blog["calls"] == 2
    client.get("/api/hot/hf-trending")
    assert blog["calls"] == 2  # still inside the 5-minute pause


# Down on the very first request, or a changed response shape: an empty list with the reason, never a 5xx.
@pytest.mark.system
@pytest.mark.parametrize("data, fail, error", [(BLOG, True, "TimeoutError"), ({"posts": []}, False, "ValueError")])
def test_hf_trending_failure_is_an_empty_list(client, blog, data, fail, error):
    blog["data"], blog["fail"] = data, fail
    r = client.get("/api/hot/hf-trending")
    assert r.status_code == 200
    assert r.json() == {"source": hot.HF_BLOG_API, "fetched_at": None, "stale": False, "articles": [], "error": error}


def test_fetch_hf_blog_asks_the_blog_api_with_a_timeout(monkeypatch):
    seen = {}

    class Response:
        def raise_for_status(self):
            seen["checked"] = True

        def json(self):
            return BLOG

    def get(url, timeout, headers):
        seen.update(url=url, timeout=timeout, agent=headers["User-Agent"])
        return Response()

    monkeypatch.setattr(hot.httpx, "get", get)
    assert hot.fetch_hf_blog() == BLOG
    assert seen == {"url": hot.HF_BLOG_API, "timeout": 6, "agent": "researchpulse (AC215 course project)",
                    "checked": True}
