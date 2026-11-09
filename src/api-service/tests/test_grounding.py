# Structured explanations (api/grounding.py) and how /explain uses them. No Gemini, no ChromaDB: the model's
# answer is a canned JSON string, the evidence a list of dicts shaped like retrieve() output.
"""Structured output + citation checks for GET /api/topics/{topic_id}/explain."""
import json

import pytest

import api.main as api_main
from api import grounding

EVIDENCE = [
    {"similarity": 0.62, "post_id": "neurips2025-11", "title": "TinyVLM", "url": "https://example.org/a",
     "platform": "conference", "community": "NeurIPS 2025", "day": "2025-12-01",
     "text": "TinyVLM. A vision language model distilled to run on mobile phones with int4 quantization."},
    {"similarity": 0.55, "post_id": "iclr2025-7", "title": "EdgeBench", "url": "https://example.org/b",
     "platform": "conference", "community": "ICLR 2025", "day": "2025-04-24",
     "text": "EdgeBench. A benchmark of on-device multimodal inference latency and memory on edge hardware."},
]


def answer(**over) -> str:
    a = {"drivers": [
        {"claim": "Distillation and int4 quantization let vision language models run on mobile phones.",
         "evidence_ids": [1]},
        {"claim": "New benchmarks measure on-device multimodal latency on edge hardware.", "evidence_ids": [2]}],
        "confidence": "high", "insufficient_evidence": False,
        "summary": "Small VLMs now run on phones [1], and benchmarks track their edge latency [2]."}
    a.update(over)
    return json.dumps(a)


# ------------------------------------------------------------------ unit: parsing
@pytest.mark.parametrize("text, ok", [
    (answer(), True),
    ("```json\n" + answer() + "\n```", True),  # fenced JSON from a model that ignored the mime type
    ("Edge VLMs are rising [1].", False),  # plain text
    ('{"summary": "x"}', False),  # wrong shape: no drivers
    ("[1, 2]", False),
    ("", False),
])
def test_parse_structured(text, ok):
    assert (grounding.parse_structured(text) is not None) is ok


# ------------------------------------------------------------------ unit: citation checks
def test_valid_answer_passes_and_keeps_high_confidence():
    g = grounding.ground(answer(), EVIDENCE)
    c, s = g["citation_check"], g["structured"]
    assert c["ok"] and c["invalid_ids"] == [] and c["cited_ids"] == [1, 2]
    assert c["n_claims"] == 2 == c["claims_with_citation"] and c["weak_claims"] == 0
    assert s["confidence"] == "high" and s["confidence_reasons"] == []
    assert s["drivers"][0]["papers"] == [{"id": 1, "paper_id": "neurips2025-11", "title": "TinyVLM",
                                          "url": "https://example.org/a"}]
    assert g["explanation"].startswith("Small VLMs now run on phones [1]")


def test_hallucinated_citation_is_removed_reported_and_lowers_confidence():
    a = answer(drivers=[{"claim": "Int4 quantization lets vision language models run on phones.",
                         "evidence_ids": [1, 7]}],
               summary="VLMs run on phones [1][7].")
    g = grounding.ground(a, EVIDENCE)
    assert g["citation_check"]["invalid_ids"] == [7] and not g["citation_check"]["ok"]
    assert g["structured"]["drivers"][0]["evidence_ids"] == [1]  # 7 dropped
    assert "[7]" not in g["explanation"] and "[1]" in g["explanation"]  # never link a citation to nothing
    assert g["structured"]["confidence"] == "low"
    assert any("not retrieved" in r for r in g["structured"]["confidence_reasons"])


def test_driver_without_citation_is_flagged():
    a = answer(drivers=[{"claim": "Everyone is excited about this.", "evidence_ids": []}], confidence="medium")
    g = grounding.ground(a, EVIDENCE)
    assert g["citation_check"]["claims_with_citation"] == 0 and not g["citation_check"]["ok"]
    assert g["structured"]["drivers"][0]["supported"] is False
    assert g["structured"]["confidence"] == "low"


def test_claim_unrelated_to_its_source_has_low_support():
    a = answer(drivers=[{"claim": "Protein folding with reinforcement learning drives the trend.",
                         "evidence_ids": [1]}])
    g = grounding.ground(a, EVIDENCE)
    d = g["structured"]["drivers"][0]
    assert d["support"] < grounding.SUPPORT_MIN and d["supported"] is False
    assert g["citation_check"]["weak_claims"] == 1
    assert g["structured"]["confidence"] == "medium"  # capped from high


@pytest.mark.parametrize("best, expected", [(0.9, "high"), (0.45, "medium"), (0.2, "low")])
def test_retrieval_strength_caps_confidence(best, expected):
    ev = [{**e, "similarity": best} for e in EVIDENCE]
    assert grounding.ground(answer(), ev)["structured"]["confidence"] == expected


def test_model_saying_insufficient_evidence_is_low():
    g = grounding.ground(answer(insufficient_evidence=True), EVIDENCE)
    assert g["structured"]["confidence"] == "low" and g["structured"]["insufficient_evidence"] is True


def test_model_can_lower_but_rules_never_raise_confidence():
    assert grounding.ground(answer(confidence="low"), EVIDENCE)["structured"]["confidence"] == "low"


def test_plain_text_answer_checks_inline_markers():
    g = grounding.ground("Edge VLMs are rising [1] [3].", EVIDENCE)
    assert g["structured"] is None and g["explanation"] == "Edge VLMs are rising [1] [3]."
    assert g["citation_check"]["invalid_ids"] == [3] and g["citation_check"]["ok"] is False


def test_empty_summary_falls_back_to_claims():
    g = grounding.ground(answer(summary=""), EVIDENCE)
    assert g["explanation"].startswith("Distillation and int4") and "[1]" in g["explanation"]


def test_prompt_numbers_evidence_and_asks_for_abstention():
    p = grounding.build_prompt({"label": "edge vlms", "keywords": ["vlm", "edge"]}, {"volume_7d": 3}, EVIDENCE)
    assert "[1] (conference NeurIPS 2025 2025-12-01) TinyVLM." in p and "[2] (conference ICLR 2025" in p
    assert "insufficient_evidence" in p and "ONLY" in p


# ------------------------------------------------------------------ integration: /explain end to end
def _fake_gemini(monkeypatch, text, seen):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": text}]}}]}

    def fake_post(url, headers, json, timeout):
        seen["body"] = json
        return FakeResponse()

    monkeypatch.setattr(api_main.httpx, "post", fake_post)


@pytest.mark.integration
def test_explain_requests_json_schema_and_returns_checked_structure(client, monkeypatch):
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: EVIDENCE)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    seen = {}
    _fake_gemini(monkeypatch, answer(drivers=[{"claim": "Int4 quantization runs vision language models on phones.",
                                               "evidence_ids": [1, 9]}]), seen)
    body = client.get("/api/topics/1/explain").json()
    cfg = seen["body"]["generationConfig"]
    assert cfg["responseMimeType"] == "application/json" and cfg["responseSchema"] == grounding.EXPLANATION_SCHEMA
    assert body["llm"] == "gemini-3.5-flash" and body["structured"]["drivers"][0]["evidence_ids"] == [1]
    assert body["citation_check"]["invalid_ids"] == [9] and body["structured"]["confidence"] == "low"
    assert isinstance(body["llm_latency_ms"], int) and body["evidence"] == EVIDENCE


@pytest.mark.integration
def test_explain_structured_off_uses_free_text_prompt(client, monkeypatch):
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: EVIDENCE)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("EXPLAIN_STRUCTURED", "0")
    seen = {}
    _fake_gemini(monkeypatch, "Small VLMs run on phones [1].", seen)
    body = client.get("/api/topics/1/explain").json()
    assert "generationConfig" not in seen["body"]
    assert body["structured"] is None and body["citation_check"]["ok"] is True
    assert body["explanation"] == "Small VLMs run on phones [1]."
