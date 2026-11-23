"""Tests of GET /api/posts/search (api/post_search.py): post search over the warehouse + weekly mention curve.

unit    the pure helpers: matching, cosine scores, weekly curve with zero weeks, summary numbers
system  the endpoint through the FastAPI app on the tiny snapshot (tests/conftest.py, write_snapshot):
        - lexical only (the snapshot has no embeddings.npy, like the e2e stack)
        - semantic + lexical with a small embeddings.npy and a fixed query vector (no model download)
"""
import numpy as np
import pandas as pd
import pytest

from api import post_search as ps
from conftest import SID

PLATFORMS = ("hn", "arxiv", "hf")


@pytest.fixture(autouse=True)
def _clear_index():
    ps._index.cache_clear()
    ps._embedder.cache_clear()
    yield
    ps._index.cache_clear()
    ps._embedder.cache_clear()


# --------------------------------------------------------------------------- unit
def test_lexical_hits_is_case_insensitive_and_literal():
    text = pd.Series(["Decision Models for agents", "decision  models", "C++ inference", None, "nothing"])
    assert ps.lexical_hits(text, "decision models").tolist() == [True, False, False, False, False]
    # regex characters in the query are matched literally, extra spaces in the query are collapsed
    assert ps.lexical_hits(text, "c++").tolist() == [False, False, True, False, False]
    assert ps.lexical_hits(text, "  decision   models ").tolist()[0] is True


def test_normalize_and_cosine_scores_match_numpy():
    rng = np.random.default_rng(0)
    emb = rng.normal(size=(7, 5)).astype(np.float32)
    vecs = ps.normalize_rows(emb, chunk=3)  # several chunks
    assert vecs.dtype == np.float16
    assert np.allclose(np.linalg.norm(vecs.astype(np.float32), axis=1), 1, atol=1e-2)
    q = rng.normal(size=5)
    expected = (emb / np.linalg.norm(emb, axis=1, keepdims=True)) @ (q / np.linalg.norm(q))
    assert np.allclose(ps.cosine_scores(vecs, q, chunk=2), expected, atol=1e-2)


def test_week_start_is_monday_and_timezone_free():
    weeks = ps.week_start(pd.Series(pd.to_datetime(["2026-10-01T23:00Z", "2026-10-04T10:00Z", "2026-10-05T00:00Z"])))
    assert [w.date().isoformat() for w in weeks] == ["2026-09-28", "2026-09-28", "2026-10-05"]
    assert weeks.dt.tz is None


def test_weekly_curve_fills_empty_weeks_and_computes_share():
    weeks = pd.Series(pd.to_datetime(["2026-09-07", "2026-09-07", "2026-09-07", "2026-09-21", "2026-09-21"]))
    platforms = pd.Series(["hn", "arxiv", "arxiv", "hn", "hf"])
    hit = np.array([True, True, False, False, True])
    all_weeks = pd.date_range("2026-09-07", "2026-09-21", freq="W-MON")
    totals = weeks.value_counts()
    curve = ps.weekly_curve(weeks, platforms, hit, all_weeks, totals, PLATFORMS)
    assert [r["week"] for r in curve] == ["2026-09-07", "2026-09-14", "2026-09-21"]
    assert curve[0] == {"week": "2026-09-07", "mentions": 2, "total": 3, "share": round(2 / 3, 6),
                        "hn": 1, "arxiv": 1, "hf": 0}
    assert curve[1]["mentions"] == 0 and curve[1]["total"] == 0 and curve[1]["share"] == 0.0  # gap week
    assert curve[2]["mentions"] == 1 and curve[2]["hf"] == 1 and curve[2]["share"] == 0.5


def test_weekly_curve_without_any_match():
    weeks = pd.Series(pd.to_datetime(["2026-09-07"]))
    curve = ps.weekly_curve(weeks, pd.Series(["hn"]), np.array([False]), pd.DatetimeIndex(weeks), weeks.value_counts(),
                            PLATFORMS)
    assert curve == [{"week": "2026-09-07", "mentions": 0, "total": 1, "share": 0.0, "hn": 0, "arxiv": 0, "hf": 0}]


def test_summarize_peak_and_recent_vs_prior():
    curve = [{"week": f"w{i}", "mentions": i % 3, "share": s} for i, s in enumerate([0.1] * 4 + [0.3] * 4)]
    s = ps.summarize(curve, window=4)
    assert s["mentions"] == sum(i % 3 for i in range(8))
    assert s["peak_mentions"] == 2 and s["peak_week"] == "w2"
    assert s["recent_vs_prior_share"] == pytest.approx(3.0)
    # not enough history / nothing before -> no ratio instead of a division by zero
    assert ps.summarize(curve[:5], window=4)["recent_vs_prior_share"] is None
    assert ps.summarize([{"week": "w", "mentions": 0, "share": 0.0}])["peak_week"] is None


def test_query_is_embedded_like_the_posts(monkeypatch, tmp_path):
    """Backend and model come from the topics manifest; a tfidf snapshot loads its fitted embedder.joblib."""
    import api.main as api_main

    made = []

    class FakeEmbedder:
        def __init__(self, backend, model):
            self.backend, self.model, self.loaded = backend, model, None
            made.append(self)

        def load(self, path):
            self.loaded = path
            return self

        def embed(self, texts):
            return np.ones((len(texts), 3))

    monkeypatch.setattr(api_main, "Embedder", FakeEmbedder)
    monkeypatch.setattr(api_main, "DATA_ROOT", tmp_path)
    v = ps.query_vector({"params": {"embedding_backend": "fastembed", "embedding_model": "m1"}}, "sid1", "x")
    assert v.tolist() == [1, 1, 1]
    assert (made[0].backend, made[0].model, made[0].loaded) == ("fastembed", "m1", None)
    ps.query_vector({"params": {"embedding_backend": "tfidf", "embedding_model": "m2"}}, "sid2", "x")
    assert made[1].loaded == tmp_path / "topics" / "sid2" / "embedder.joblib"


# --------------------------------------------------------------------------- system: lexical only
@pytest.mark.system
def test_lexical_search_without_embeddings(client):
    r = client.get("/api/posts/search", params={"q": "VLM"})
    assert r.status_code == 200
    body = r.json()
    assert body["semantic_available"] is False
    # hn:1 "Show HN: tiny VLM on a phone" and hn:2 "VLMs at the edge"; hn:99 is not in this snapshot's topics
    assert body["matches"] == {"total": 2, "semantic": 0, "lexical": 2, "searched": 4}
    assert sum(w["mentions"] for w in body["weekly"]) == 2
    assert sum(w["total"] for w in body["weekly"]) == 4
    assert {p["post_id"] for p in body["posts"]} == {"hn:1", "hn:2"}
    assert body["posts"][0]["post_id"] == "hn:1"  # lexical only: most upvoted first
    assert all(p["match"] == "lexical" and p["similarity"] is None for p in body["posts"])
    # both matches sit in topic 1: the term already is (part of) a topic
    assert body["topics"] == [{"topic_id": 1, "label": "small vision language models", "posts": 2,
                               "share_of_matches": 1.0}]
    assert body["summary"]["mentions"] == 2


@pytest.mark.system
def test_no_match_is_an_empty_curve_not_an_error(client):
    body = client.get("/api/posts/search", params={"q": "quantum gravity"}).json()
    assert body["matches"]["total"] == 0
    assert body["posts"] == [] and body["topics"] == []
    assert body["weekly"] and all(w["mentions"] == 0 for w in body["weekly"])


@pytest.mark.system
def test_semantic_mode_falls_back_to_lexical_without_embeddings(client):
    body = client.get("/api/posts/search", params={"q": "robots", "mode": "semantic"}).json()
    assert body["semantic_available"] is False
    assert body["matches"]["lexical"] == 1  # "Policy learning for robots"


@pytest.mark.system
@pytest.mark.parametrize("params", [{"q": "ab"}, {"q": "vlm", "mode": "fuzzy"}, {"q": "vlm", "min_sim": 1.5},
                                    {"q": "vlm", "k": 0}, {}])
def test_bad_parameters_are_422(client, params):
    assert client.get("/api/posts/search", params=params).status_code == 422


@pytest.mark.system
def test_no_data_yet_is_503(empty_client):
    assert empty_client.get("/api/posts/search", params={"q": "vlm"}).status_code == 503


# --------------------------------------------------------------------------- system: semantic + lexical
def _with_embeddings(snapshot, rows):
    np.save(snapshot / "topics" / SID / "embeddings.npy", np.asarray(rows, dtype=np.float32))


@pytest.fixture
def semantic_client(client, snapshot, monkeypatch):
    # doc_topics row order: arxiv:1 (diffusion), hn:1 (VLM), hn:2 (VLM edge), arxiv:2 (robots)
    _with_embeddings(snapshot, [[1, 0, 0], [0, 1, 0], [0, 0.8, 0.6], [0, 0, 1]])
    # the query "points at" the VLM direction; no embedding model is loaded in the tests
    monkeypatch.setattr(ps, "query_vector", lambda idx, sid, q: np.array([0, 1, 0.1]))
    return client


@pytest.mark.system
def test_semantic_search_ranks_by_similarity(semantic_client):
    body = semantic_client.get("/api/posts/search", params={"q": "small multimodal models", "min_sim": 0.7}).json()
    assert body["semantic_available"] is True
    assert body["matches"]["semantic"] == 2 and body["matches"]["lexical"] == 0
    assert [p["post_id"] for p in body["posts"]] == ["hn:1", "hn:2"]  # cosine ~0.99 before ~0.86
    assert body["posts"][0]["similarity"] > body["posts"][1]["similarity"] >= 0.7
    assert all(p["match"] == "semantic" for p in body["posts"])


@pytest.mark.system
def test_hybrid_is_the_union_and_marks_both(semantic_client):
    body = semantic_client.get("/api/posts/search", params={"q": "tiny VLM", "min_sim": 0.9}).json()
    m = body["matches"]
    assert (m["semantic"], m["lexical"], m["total"]) == (1, 1, 1)
    assert body["posts"][0]["post_id"] == "hn:1" and body["posts"][0]["match"] == "both"
    lex_only = semantic_client.get("/api/posts/search", params={"q": "tiny VLM", "mode": "lexical"}).json()
    assert lex_only["matches"]["semantic"] == 0


@pytest.mark.system
def test_k_limits_example_posts(semantic_client):
    body = semantic_client.get("/api/posts/search", params={"q": "anything", "min_sim": 0.2, "k": 1}).json()
    assert body["matches"]["total"] >= 2 and len(body["posts"]) == 1


@pytest.mark.integration
def test_mismatched_embeddings_fall_back_to_lexical(client, snapshot):
    _with_embeddings(snapshot, [[1, 0, 0]])  # 1 row for 4 posts: e.g. a stale file
    body = client.get("/api/posts/search", params={"q": "VLM"}).json()
    assert body["semantic_available"] is False and body["matches"]["total"] == 2
