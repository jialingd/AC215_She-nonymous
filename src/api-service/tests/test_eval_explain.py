# Offline /explain evaluation (api/eval_explain.py). Gemini is replaced by a fake that answers explain() and the two
# judges by looking at which response schema was requested; data comes from the tiny snapshot in conftest.py.
"""Faithfulness / citation / retrieval-relevance evaluation of /explain."""
import csv
import json

import pytest

import api.main as api_main
from api import eval_explain as ee
from api import grounding

EVIDENCE = [
    {"similarity": 0.6, "post_id": "p1", "title": "TinyVLM", "url": "u1", "platform": "conference",
     "community": "NeurIPS 2025", "day": "2025-12-01",
     "text": "TinyVLM. A vision language model distilled to run on mobile phones with int4 quantization."},
    {"similarity": 0.5, "post_id": "p2", "title": "Protein", "url": "u2", "platform": "conference",
     "community": "ICML 2025", "day": "2025-07-01", "text": "Protein structure prediction with diffusion."},
]


def fake_generate(prompt, model, backend, response_schema=None):
    if response_schema is grounding.EXPLANATION_SCHEMA:
        return json.dumps({"drivers": [
            {"claim": "Int4 quantization lets vision language models run on mobile phones.", "evidence_ids": [1]},
            {"claim": "Robots learn faster with protein folding.", "evidence_ids": [2, 5]}],
            "confidence": "high", "insufficient_evidence": False, "summary": "VLMs run on phones [1]."})
    if response_schema is ee.CLAIM_JUDGE_SCHEMA:
        return json.dumps({"reason": "r", "verdict": "supported" if "phones" in prompt.split("Abstracts:")[0]
                           else "unsupported"})
    if response_schema is ee.RELEVANCE_JUDGE_SCHEMA:
        return json.dumps({"grades": [{"id": 1, "grade": 2}, {"id": 2, "grade": 0}]})
    return "VLMs run on phones [1] [4]."  # free-text mode (EXPLAIN_STRUCTURED=0)


@pytest.fixture
def llm(client, monkeypatch):
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: EVIDENCE)
    monkeypatch.setattr(api_main, "generate", fake_generate)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    return client


def test_ndcg_and_kappa():
    assert ee.ndcg([2, 0, 1], 3) == pytest.approx((3 + 1 / 2) / (3 + 1 / 1.5849625), rel=1e-4)
    assert ee.ndcg([0, 0], 2) == 0.0 and ee.ndcg([2, 2], 2) == 1.0
    assert ee.cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]) == 1.0
    assert ee.cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]) == 0.0


def test_run_one_with_judge_scores_claims_and_retrieval(llm):
    row = ee.run_one(1, judge=True, k=5)
    assert [c["verdict"] for c in row["claims"]] == ["supported", "unsupported"]
    assert row["relevance"] == [2, 0]
    assert row["check"]["invalid_ids"] == [5]


@pytest.mark.integration
def test_main_compare_writes_report_and_metrics(llm, snapshot, tmp_path):
    report = ee.main(["--topics", "2", "--judge", "--compare", "--export-annotations", str(tmp_path / "a.csv")])
    s, f = report["modes"]["structured"]["metrics"], report["modes"]["free_text"]["metrics"]
    assert s["n_topics"] == 2 and s["parse_rate"] == 1.0 and f["parse_rate"] == 0.0
    assert s["citation_valid_rate"] == 0.0 and f["citation_valid_rate"] == 0.0  # [5] and [4] are hallucinated
    assert s["claim_citation_rate"] == 1.0 and s["faithfulness_supported"] == 0.5
    assert s["retrieval_precision@5"] == 0.5 and 0 < s["retrieval_ndcg@5"] <= 1
    assert s["lexical_support_mean_supported"] > s["lexical_support_mean_not_supported"]
    saved = json.loads((snapshot / "eval" / "explain" / f"{report['snapshot_id']}.json").read_text())
    assert set(saved["modes"]) == {"structured", "free_text"}
    assert len((snapshot / "experiments" / "explain_eval.jsonl").read_text().splitlines()) == 2
    rows = list(csv.DictReader(open(tmp_path / "a.csv")))
    assert len(rows) == 4 and rows[0]["human"] == "" and "TinyVLM" in rows[0]["cited_abstracts"]


def test_agreement_from_filled_csv(tmp_path):
    p = tmp_path / "a.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["topic_id", "claim", "cited_abstracts", "human", "judge_verdict"])
        w.writerows([[1, "c", "x", "supported", "supported"], [1, "c", "x", "Unsupported", "unsupported"],
                     [2, "c", "x", "partial", "supported"], [2, "c", "x", "", "supported"]])
    out = ee.main(["--agreement", str(p)])
    assert out["n"] == 3 and out["accuracy"] == pytest.approx(0.667, abs=1e-3)


def test_main_refuses_without_llm(client, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_CLOUD_PROJECT", raising=False)
    with pytest.raises(SystemExit):
        ee.main(["--topics", "1"])
