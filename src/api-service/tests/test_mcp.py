"""Tests of the remote MCP server, POST /mcp (api/mcp_server.py).

The real FastAPI app on the tiny test snapshot (conftest.py), spoken to in JSON-RPC the way an MCP client such as
Claude does: initialize, tools/list, tools/call. No network: retrieval is stubbed and there is no LLM, so
explain_topic returns the template answer, as in CI and the e2e stack.
"""
import json

import pytest

from api import mcp_server

HEADERS = {"accept": "application/json, text/event-stream", "content-type": "application/json",
           "mcp-protocol-version": "2025-06-18"}
TOOLS = {"get_trends", "get_hot", "get_topic", "explain_topic", "search_posts", "search_papers"}


@pytest.fixture
def mcp(client):
    """The test client with the app's lifespan running (the MCP session manager lives there). The manager may be
    started once per instance; the tests start it once each, so the flag is reset before every test."""
    mcp_server.mcp.session_manager._has_started = False
    with client:
        yield client


def rpc(client, method, params=None, id_=1):
    r = client.post("/mcp", headers=HEADERS, json={"jsonrpc": "2.0", "id": id_, "method": method,
                                                   **({"params": params} if params is not None else {})})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("application/json")  # json_response: no SSE stream to proxy
    body = r.json()
    assert "error" not in body, body
    return body["result"]


def call(client, name, args=None) -> dict:
    res = rpc(client, "tools/call", {"name": name, "arguments": args or {}})
    assert not res.get("isError"), res
    return json.loads(res["content"][0]["text"])


def test_initialize(mcp):
    res = rpc(mcp, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                  "clientInfo": {"name": "pytest", "version": "0"}})
    assert res["serverInfo"]["name"] == "ResearchPulse"
    assert "tools" in res["capabilities"]
    assert "get_trends" in res["instructions"]


def test_tools_are_listed_and_read_only(mcp):
    tools = {t["name"]: t for t in rpc(mcp, "tools/list", {})["tools"]}
    assert set(tools) == TOOLS
    for t in tools.values():
        assert t["annotations"]["readOnlyHint"] is True
        assert t["description"]
    assert tools["search_posts"]["inputSchema"]["required"] == ["query"]


def test_stateless_no_session_needed(mcp):
    """Any pod can answer any request: a tools/call works without initialize or an mcp-session-id."""
    r = mcp.post("/mcp", headers=HEADERS, json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert r.status_code == 200
    assert "mcp-session-id" not in r.headers


def test_get_trends_matches_rest(mcp):
    out = call(mcp, "get_trends", {"limit": 2})
    rest = mcp.get("/api/trends?limit=2").json()
    assert [t["topic_id"] for t in out["topics"]] == [t["topic_id"] for t in rest["topics"]]
    assert out["asof"] == rest.get("asof")


def test_get_topic_and_unknown_topic(mcp):
    tid = call(mcp, "get_trends", {"limit": 1})["topics"][0]["topic_id"]
    out = call(mcp, "get_topic", {"topic_id": tid})
    assert out["topic_id"] == tid and out["label"]
    assert "error" in call(mcp, "get_topic", {"topic_id": 99999})  # readable error, not a protocol failure


def test_explain_topic_without_llm(mcp, monkeypatch):
    import api.main as m

    monkeypatch.setattr(m, "retrieve", lambda q, k=5, topic_id=None: [
        {"similarity": 0.8, "text": "A paper.", "title": "Paper A", "platform": "kb", "community": "NeurIPS",
         "day": "2024-12-01", "url": "https://example.org/a"}])
    tid = call(mcp, "get_trends", {"limit": 1})["topics"][0]["topic_id"]
    out = call(mcp, "explain_topic", {"topic_id": tid})
    assert out["explanation"]
    assert "note" in out  # template answer is flagged
    assert out["evidence"][0] == {"n": 1, "title": "Paper A", "source": "kb", "venue": "NeurIPS",
                                  "date": "2024-12-01", "url": "https://example.org/a", "similarity": 0.8,
                                  "text": "A paper."}
    assert "error" in call(mcp, "explain_topic", {"topic_id": 99999})


def test_search_papers(mcp, monkeypatch):
    import api.main as m

    monkeypatch.setattr(m, "retrieve", lambda q, k=5, topic_id=None: [
        {"similarity": 0.7, "text": "t", "title": f"P{i}", "community": "ICML", "day": "2025-07-01", "url": None}
        for i in range(k)])
    out = call(mcp, "search_papers", {"query": "diffusion language models", "k": 2})
    assert [p["title"] for p in out["papers"]] == ["P0", "P1"]


def test_input_validation(mcp):
    res = rpc(mcp, "tools/call", {"name": "search_posts", "arguments": {"query": "ab"}})
    assert res["isError"] is True
    res = rpc(mcp, "tools/call", {"name": "get_trends", "arguments": {"limit": 50}})
    assert res["isError"] is True


def test_get_hot(mcp):
    out = call(mcp, "get_hot", {"limit": 3})
    assert "available" in out
    assert len(out.get("topics", [])) <= 3


def test_rest_api_unchanged(mcp):
    assert mcp.get("/health").status_code == 200
    assert mcp.get("/mcp/").status_code in (404, 405)  # only the exact path; no redirect


def test_search_posts(mcp):
    out = call(mcp, "search_posts", {"query": "language models"})
    assert out["query"] == "language models"
    assert {"matches", "by_quarter", "in_topics", "example_posts"} <= set(out)
