# Tests the precomputed explanations: api/precompute.py (the batch step) and how /explain serves its file.
# No network: retrieval and Gemini are replaced by stand-ins, the data is the tiny snapshot of conftest.py.
# Run only this file: just test -k test_precompute   (no Docker: just test-local -k test_precompute)
"""Precomputed "why is it rising" explanations: written once per snapshot, served without calling the LLM."""
import json

import pytest

import api.main as api_main
from api import precompute
from conftest import RAG_SID, SID

EVIDENCE = [{"similarity": 0.9, "text": "A small VLM for phones", "platform": "kb", "community": "NeurIPS",
             "day": "2025-12-01", "url": "https://example.org/p"}]
CFG = {"top_n": 2, "k": 4, "retries": 0, "delay_seconds": 0}


@pytest.fixture
def llm(client, monkeypatch):
    """A configured LLM and retriever that never leave the process. llm["calls"] lists the prompts sent;
    llm["fail"] is a set of strings; a call whose prompt contains one of them raises."""
    state = {"calls": [], "fail": set()}

    def generate(prompt, model, backend):
        state["calls"].append(prompt)
        if any(text in prompt for text in state["fail"]):
            raise RuntimeError("Gemini down")
        return f"answer {len(state['calls'])} [1]"

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: EVIDENCE)
    monkeypatch.setattr(api_main, "generate", generate)
    return state


def stored(snapshot):
    return json.loads((snapshot / "explanations" / SID / "explanations.json").read_text())


# The step writes one answer per top topic, tied to the trends and rag snapshots, with a manifest.
@pytest.mark.integration
def test_run_writes_file_and_manifest(client, snapshot, llm):
    result = precompute.run(CFG)
    assert result == {"topics_requested": 2, "stored": 2, "llm_failed": 0, "no_evidence": 0, "status": "written"}
    doc = stored(snapshot)
    assert doc["trends_snapshot"] == SID and doc["rag_snapshot"] == RAG_SID and doc["k"] == 4
    assert set(doc["topics"]) == {"1", "0"}  # the first two topics of trends.json, in ranking order
    assert doc["topics"]["1"]["explanation"] == "answer 1 [1]" and doc["topics"]["1"]["evidence"] == EVIDENCE
    manifest = json.loads((snapshot / "explanations" / SID / "manifest.json").read_text())
    assert [p["stage"] for p in manifest["parents"]] == ["trends", "rag"]
    assert manifest["metrics"]["stored"] == 2 and manifest["files"][0]["name"] == "explanations.json"


# /explain answers from the file: no retrieval, no LLM call, and it says so.
@pytest.mark.system
def test_explain_serves_precomputed_answer(client, llm, monkeypatch):
    precompute.run(CFG)
    llm["calls"].clear()
    monkeypatch.setattr(api_main, "retrieve", lambda *a, **kw: pytest.fail("retrieval must not run"))
    body = client.get("/api/topics/1/explain", params={"k": 4}).json()
    assert body["explanation"] == "answer 1 [1]" and body["precomputed"] is True and body["generated_at"]
    assert body["llm"] == "gemini-3.5-flash" and body["evidence"] == EVIDENCE and llm["calls"] == []


# A topic outside the top n, or another k, is generated live once and then answered from memory.
@pytest.mark.system
def test_explain_live_fallback_is_cached(client, llm):
    precompute.run(CFG)
    llm["calls"].clear()
    first = client.get("/api/topics/2/explain", params={"k": 4}).json()   # topic 2 is third in the ranking
    again = client.get("/api/topics/2/explain", params={"k": 4}).json()
    assert first["precomputed"] is False and first == again and len(llm["calls"]) == 1
    other_k = client.get("/api/topics/1/explain", params={"k": 5}).json()  # stored with k=4
    assert other_k["precomputed"] is False and len(llm["calls"]) == 2


# A failed LLM call is not stored (the api would show a template all day) and not cached: the next request retries.
@pytest.mark.system
def test_failed_answers_are_neither_stored_nor_cached(client, snapshot, llm):
    llm["fail"].add("Topic keywords: vlm")  # topic 1
    result = precompute.run(CFG)
    assert result["stored"] == 1 and result["llm_failed"] == 1 and set(stored(snapshot)["topics"]) == {"0"}
    body = client.get("/api/topics/1/explain", params={"k": 4}).json()
    assert body["llm"] is None and body["llm_error"] == "RuntimeError" and body["precomputed"] is False
    llm["fail"].clear()
    assert client.get("/api/topics/1/explain", params={"k": 4}).json()["llm"] == "gemini-3.5-flash"


# Every call failed -> nothing written and exit code 1; no LLM configured -> nothing written, exit code 0.
def test_exit_codes(client, snapshot, llm, monkeypatch):
    monkeypatch.setattr(precompute, "settings", lambda: CFG)
    llm["fail"].add("Topic keywords")  # every topic
    assert precompute.main() == 1 and not (snapshot / "explanations").exists()
    monkeypatch.delenv("GEMINI_API_KEY")
    assert precompute.run(CFG)["status"] == "skipped_no_llm" and precompute.main() == 0
    assert not (snapshot / "explanations").exists()


# A file made for another rag snapshot has other evidence than retrieval returns now: it is ignored.
@pytest.mark.system
def test_file_of_another_rag_snapshot_is_ignored(client, snapshot, llm):
    precompute.run(CFG)
    path = snapshot / "explanations" / SID / "explanations.json"
    path.write_text(json.dumps({**json.loads(path.read_text()), "rag_snapshot": "20260101T000000Z-old000"}))
    api_main.reset_explain_caches()
    assert client.get("/api/topics/1/explain", params={"k": 4}).json()["precomputed"] is False


# A file that appears after the api already looked for it is picked up (the step ends after trends/LATEST moves).
@pytest.mark.system
def test_file_written_later_is_picked_up(client, llm, monkeypatch):
    assert client.get("/api/topics/0/explain", params={"k": 4}).json()["precomputed"] is False
    precompute.run(CFG)
    assert client.get("/api/topics/1/explain", params={"k": 4}).json()["precomputed"] is False  # checked < 60 s ago
    api_main._PRECOMPUTED["checked"] -= 61
    assert client.get("/api/topics/1/explain", params={"k": 4}).json()["precomputed"] is True


# EXPLANATIONS_TOP_N overrides explanations.top_n of the config (a first try on a few topics).
def test_top_n_can_be_overridden_by_the_environment(monkeypatch):
    monkeypatch.delenv("EXPLANATIONS_TOP_N", raising=False)
    assert precompute.settings()["top_n"] == 50 and precompute.settings()["k"] == 4
    monkeypatch.setenv("EXPLANATIONS_TOP_N", "3")
    assert precompute.settings()["top_n"] == 3


# Regression (first real run, 2026-12-02): the api never downloads trends/<sid>/manifest.json, so reading it for the
# lineage crashed after the LLM calls. A missing parent manifest must not lose the generated answers.
@pytest.mark.integration
def test_missing_parent_manifest_does_not_lose_the_answers(client, snapshot, llm):
    (snapshot / "trends" / SID / "manifest.json").unlink()
    assert precompute.run(CFG)["status"] == "written" and set(stored(snapshot)["topics"]) == {"1", "0"}
    manifest = json.loads((snapshot / "explanations" / SID / "manifest.json").read_text())
    assert manifest["parents"][0] == {"stage": "trends", "snapshot_id": SID, "files": {}}
    assert manifest["parents"][1]["stage"] == "rag"


# Regression (first real run): papers far from the topic must not be handed to the LLM. Below
# explanations.min_similarity the explanation is written from the topic's own posts, says so, and is precomputed
# like any other answer; the unrelated papers are neither in the prompt nor in the evidence.
@pytest.mark.system
def test_unrelated_papers_are_replaced_by_the_topic_posts(client, snapshot, llm, monkeypatch):
    weak = [{**EVIDENCE[0], "similarity": 0.38}, {**EVIDENCE[0], "similarity": 0.25}]
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: weak)
    body = client.get("/api/topics/1/explain", params={"k": 4}).json()
    assert body["evidence_type"] == "topic_posts" and body["low_similarity"] == 0.38 and body["llm"]
    assert [e["post_id"] for e in body["evidence"]] == ["hn:1", "hn:2"]
    assert "tiny VLM on a phone" in llm["calls"][-1] and "A small VLM for phones" not in llm["calls"][-1]
    assert precompute.run(CFG)["stored"] == 2 and stored(snapshot)["topics"]["1"]["evidence_type"] == "topic_posts"
    # a paper at the threshold is used as before
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: [{**EVIDENCE[0], "similarity": 0.4}])
    api_main.reset_explain_caches()
    (snapshot / "explanations" / SID / "explanations.json").unlink()
    assert client.get("/api/topics/1/explain", params={"k": 4}).json()["evidence_type"] == "papers"


# A topic with only papers (no HN story) still gets an explanation: from its own newest papers. If the LLM fails
# the page keeps the template and the posts.
@pytest.mark.system
def test_topic_posts_fallback_for_a_paper_only_topic_and_llm_failure(client, llm, monkeypatch):
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: [])
    body = client.get("/api/topics/0/explain", params={"k": 4}).json()   # topic 0 holds one arXiv paper
    assert [e["post_id"] for e in body["evidence"]] == ["arxiv:1"] and body["evidence_type"] == "topic_posts"
    llm["fail"].add("Topic keywords")
    body = client.get("/api/topics/2/explain", params={"k": 4}).json()
    assert body["llm"] is None and body["llm_error"] == "RuntimeError" and body["evidence"][0]["post_id"] == "arxiv:2"
