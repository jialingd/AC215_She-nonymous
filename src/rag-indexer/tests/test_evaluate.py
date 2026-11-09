# Offline retrieval evaluation (rag/evaluate.py) on a small synthetic knowledge base with the tfidf backend:
# no model download, no ChromaDB, runs in a second.
"""Retrieval metrics, test-set construction and the end-to-end eval run."""
import json

import numpy as np
import pandas as pd
import pytest

from rag import evaluate as ev

TOPICS = {
    "diffusion": "diffusion denoising score sampler noise schedule image generation guidance",
    "rl": "reinforcement policy reward agent exploration value bellman offline",
    "vlm": "vision language multimodal image caption grounding visual encoder",
    "graph": "graph neural message passing node edge molecule spectral",
    "llm": "language model token transformer reasoning chain thought decoding",
    "privacy": "differential privacy federated client gradient noise membership",
}


def synthetic_papers(n_per_topic: int = 15, seed: int = 0) -> pd.DataFrame:
    """Papers whose abstracts mix their topic's words with a few rare 'signature' words, so each paper is
    findable but not trivially (all papers of a topic share most words)."""
    rng = np.random.default_rng(seed)
    rows = []
    for t, vocab in TOPICS.items():
        words = vocab.split()
        for i in range(n_per_topic):
            sig = [f"{t}sig{i}x{j}" for j in range(3)]  # 3 rare words unique to this paper
            body = list(rng.choice(words, 60)) + sig + list(rng.choice(words, 40))
            rows.append({"paper_id": f"{t}-{i}", "title": f"{words[0].title()} study {i} {sig[0]}",
                         "abstract": " ".join(body), "venue": ["NeurIPS", "ICML", "ICLR"][i % 3]})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ unit: metrics
def test_metrics_on_known_ranks():
    m = ev.metrics(pd.Series([1, 2, None, 10]))
    assert m["recall@1"] == 0.25 and m["recall@5"] == 0.5 and m["recall@10"] == 0.75
    assert m["mrr@10"] == pytest.approx((1 + 0.5 + 0 + 0.1) / 4)
    assert m["ndcg@10"] == pytest.approx((1 + 1 / np.log2(3) + 0 + 1 / np.log2(11)) / 4)


def test_bootstrap_interval_contains_point_estimate():
    ranks = pd.Series([1, 3, None, 2, 8, 1, None, 4] * 10)
    ci = ev.bootstrap_ci(ranks, n_boot=300, seed=1)
    lo, hi = ci["recall@5_ci95"]
    assert lo <= ev.metrics(ranks)["recall@5"] <= hi and hi - lo > 0


def test_rank_pools_chunks_to_papers_and_counts_duplicates():
    # 3 chunks: two of paper A (most similar), one of paper B
    c = np.array([[1.0, 0.0], [0.99, 0.14], [0.0, 1.0]])
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    res = ev.rank_queries(np.array([[1.0, 0.0]]), c, np.array(["A", "A", "B"]), ["B"], k=10)
    row = res.iloc[0]
    assert row["rank"] == 2 and not row["top1_hit"]  # B is the 2nd PAPER, though the 3rd chunk
    assert row["dup_at5"] == pytest.approx(1 / 3)  # top chunks A, A, B -> one wasted slot


# ------------------------------------------------------------------ unit: test set
def test_queries_are_stratified_and_use_the_production_template():
    papers = synthetic_papers()
    q = ev.build_queries(papers, n_papers=30, seed=3)
    assert set(q["qtype"]) == set(ev.QUERY_TYPES)
    assert q.groupby("qtype").size().nunique() == 1  # every sampled paper gets every query type
    assert set(q["venue"]) == {"NeurIPS", "ICML", "ICLR"}
    tmpl = q[q.qtype == "explain_template"]["query"]
    assert tmpl.str.startswith("Why are researchers discussing ").all() and tmpl.str.endswith("?").all()
    # same seed -> same test set (comparisons across runs are on identical queries)
    assert q.equals(ev.build_queries(papers, n_papers=30, seed=3))


def test_custom_questions_are_added_and_unknown_papers_skipped():
    papers = synthetic_papers(5)
    custom = pd.DataFrame({"paper_id": ["rl-1", "nope"], "question": ["How do agents explore?", "x"]})
    q = ev.build_queries(papers, n_papers=6, seed=0, custom=custom)
    c = q[q.qtype == "custom"]
    assert c["paper_id"].tolist() == ["rl-1"] and c["venue"].tolist() == ["ICML"]


def test_chunking_variants():
    p = pd.DataFrame([{"paper_id": "p", "title": "T", "abstract": " ".join(["w"] * 250), "venue": "ICML"}])
    base = ev.Variant("b", "tfidf", "tfidf-svd", 200, 40, True)
    assert len(ev.chunk_corpus(p, base)) == 2
    assert ev.chunk_corpus(p, base)["text"].iloc[0].startswith("T. ")
    assert not ev.chunk_corpus(p, ev.Variant("n", "tfidf", "x", 200, 40, False))["text"].iloc[0].startswith("T. ")
    assert len(ev.chunk_corpus(p, ev.Variant("s", "tfidf", "x", 100, 20, True))) == 3


# ------------------------------------------------------------------ integration: full run on disk
@pytest.mark.integration
def test_main_writes_report_per_query_and_experiment_log(tmp_path, monkeypatch):
    import rp_common

    sid = "20261109T000000Z-evtest"
    (tmp_path / "rag" / sid).mkdir(parents=True)
    (tmp_path / "rag" / "LATEST").write_text(sid)
    synthetic_papers().to_parquet(tmp_path / "rag" / sid / "papers.parquet")
    monkeypatch.setattr(ev, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(rp_common, "DATA_ROOT", tmp_path)
    monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)
    monkeypatch.setattr(ev, "load_config", lambda: {"rag": {
        "embedding_backend": "tfidf", "embedding_model": "tfidf-svd", "chunk_words": 200, "chunk_overlap": 40}})

    report = ev.main(["--n-papers", "30", "--variants", "baseline,small_chunks,no_title", "--bootstrap", "200"])
    saved = json.loads((tmp_path / "rag" / sid / "eval" / "retrieval_eval.json").read_text())
    assert saved["n_queries"] == 90 and saved["snapshot_id"] == sid
    by = {(r["variant"], r["qtype"]): r for r in saved["results"]}
    assert set(by) == {(v, t) for v in ("baseline", "small_chunks", "no_title") for t in ("all", *ev.QUERY_TYPES)}
    for r in saved["results"]:
        assert 0 <= r["recall@1"] <= r["recall@5"] <= r["recall@10"] <= 1 and 0 <= r["mrr@10"] <= 1
    # far better than chance (5 of 90 papers in the top 5 = 0.056) even with the lexical tfidf backend
    assert by[("baseline", "all")]["recall@5"] > 0.3
    per_q = pd.read_parquet(tmp_path / "rag" / sid / "eval" / "per_query.parquet")
    assert len(per_q) == 3 * 90
    lines = (tmp_path / "experiments" / "rag_eval.jsonl").read_text().splitlines()
    assert len(lines) == 3 * 4 and json.loads(lines[0])["snapshot_id"] == sid
    assert report["n_queries"] == 90
