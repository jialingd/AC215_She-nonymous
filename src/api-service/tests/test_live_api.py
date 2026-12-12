"""Integration tests across the EXPOSED api: plain HTTP against a running api container (MS5).

Unlike test_api.py (FastAPI TestClient, in-process), these tests talk to a real server over the network, the way
the frontend and the outside world do. They run only when API_BASE_URL is set, so `pytest tests` skips them:

    bash scripts/api_integration.sh                   # starts the api image on the test snapshot, runs this file
    API_BASE_URL=http://localhost:8000 uv run --with pytest pytest -q tests/test_live_api.py   # any running api

CI (job api-integration) runs them on every pull request against the image job build pushed. The server must serve
the snapshot of tests/e2e_fixture.py (or any snapshot with at least one ranked topic) with WATCHLIST_WRITE=true.
"""
import json
import os
import urllib.error
import urllib.parse
import urllib.request

import pytest

BASE = os.environ.get("API_BASE_URL", "").rstrip("/")
TIMEOUT = float(os.environ.get("API_TIMEOUT", "60"))

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not BASE, reason="API_BASE_URL not set (no running api to test against)"),
]


def call(method: str, path: str, **params):
    """(status, parsed JSON body or raw text) of one HTTP request; errors are returned, not raised."""
    url = BASE + path + ("?" + urllib.parse.urlencode(params) if params else "")
    req = urllib.request.Request(url, method=method, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            status, raw = r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode()
    try:
        return status, json.loads(raw)
    except json.JSONDecodeError:
        return status, raw


@pytest.fixture(scope="module")
def top_topic():
    status, body = call("GET", "/api/trends", limit=1)
    assert status == 200 and body["topics"], body
    return body["topics"][0]["topic_id"]


def test_health():
    status, body = call("GET", "/health")
    assert status == 200 and body["status"] == "ok" and body["trends_snapshot"]


def test_meta_reports_snapshots_and_freshness():
    status, body = call("GET", "/api/meta")
    assert status == 200
    assert body["trends"] and body["topics"] and "freshness" in body


def test_trends_are_ranked_and_limited():
    status, body = call("GET", "/api/trends", limit=2)
    assert status == 200 and body["ranked_by"]
    topics = body["topics"]
    assert 0 < len(topics) <= 2
    assert [t["rank"] for t in topics] == list(range(1, len(topics) + 1))
    for t in topics:
        assert {"topic_id", "label", "keywords", "confidence"} <= t.keys()


@pytest.mark.parametrize("limit", [0, 101, "x"])
def test_trends_rejects_bad_limit(limit):
    assert call("GET", "/api/trends", limit=limit)[0] == 422


def test_topic_detail(top_topic):
    status, body = call("GET", f"/api/topics/{top_topic}")
    assert status == 200
    assert body["topic"] and body["daily"]
    assert {"day", "posts"} <= body["daily"][0].keys()


def test_unknown_topic_is_404():
    assert call("GET", "/api/topics/987654")[0] == 404


def test_explain_answers_without_llm(top_topic):
    # the test server has no Gemini credentials: the endpoint must still answer (template text), never a 500
    status, body = call("GET", f"/api/topics/{top_topic}/explain", k=3)
    assert status == 200 and body["explanation"] and isinstance(body["evidence"], list)


def test_search_validates_query():
    assert call("GET", "/api/search", q="ab")[0] == 422
    status, body = call("GET", "/api/search", q="diffusion models", k=3)
    assert status == 200 and isinstance(body["results"], list)


def test_post_search():
    assert call("GET", "/api/posts/search", q="ab")[0] == 422
    status, body = call("GET", "/api/posts/search", q="language models")
    assert status == 200 and isinstance(body["weekly"], list)


def test_watchlist_add_and_remove(top_topic):
    status, body = call("POST", f"/api/watchlist/{top_topic}")
    assert status == 200 and top_topic in body["topic_ids"]
    assert top_topic in call("GET", "/api/watchlist")[1]["topic_ids"]
    status, body = call("DELETE", f"/api/watchlist/{top_topic}")
    assert status == 200 and top_topic not in body["topic_ids"]


def test_hot_list_is_served_or_reported_missing():
    status, body = call("GET", "/api/hot", limit=3)
    assert status == 200 and isinstance(body["available"], bool), body
    assert len(body["topics"]) <= 3 and (body["available"] or body["topics"] == [])
    for t in body["topics"]:
        assert t["label"] and t["heat"] > 0 and isinstance(t["stories"], list)
    assert call("GET", "/api/hot", limit=0)[0] == 422


def test_openapi_lists_the_public_endpoints():
    status, body = call("GET", "/openapi.json")
    assert status == 200
    paths = body["paths"]
    for path in ("/health", "/api/trends", "/api/search", "/api/meta", "/api/hot", "/api/hot/hf-trending"):
        assert path in paths, path
    assert any(p.startswith("/api/topics/{") for p in paths)
