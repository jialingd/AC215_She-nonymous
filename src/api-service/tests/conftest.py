"""Shared pytest setup for the api-service tests.

1. Make `import api.main` work both inside the container (package installed in /opt/venv)
   and when running from a checkout (`uv run --with pytest pytest tests`).
2. Register the four test types as markers. A test without a type marker is treated as `unit`, so only
   integration / system / smoke tests need an explicit `@pytest.mark.<type>`.
   Select a type with -m, e.g. `just test -m smoke` or `just test -m "not integration"`.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEST_TYPES = {
    "unit": "one function on in-memory inputs (default for unmarked tests)",
    "integration": "several parts together (files on disk, bucket stand-in, chained steps)",
    "system": "the whole service through its public interface (e.g. the REST API over a full snapshot)",
    "smoke": "fast check that something starts and returns output of the right shape",
}


def pytest_configure(config):
    for name, desc in TEST_TYPES.items():
        config.addinivalue_line("markers", f"{name}: {desc}")


def pytest_collection_modifyitems(items):
    for item in items:
        if not any(item.get_closest_marker(t) for t in TEST_TYPES):
            item.add_marker(pytest.mark.unit)


# ---------------------------------------------------------------- fixtures
import json  # noqa: E402

import pandas as pd  # noqa: E402

SID = "20261020T000000Z-test01"  # snapshot id shared by topics/ and trends/, like a real pipeline run
RAG_SID = "20261020T000000Z-rag001"


def write_snapshot(root: Path) -> Path:
    """Write a tiny but complete pipeline output (the files the api reads) under root, like data/ after `just run`.

    3 topics (+ the HDBSCAN outlier topic -1), 4 days of topic_daily, 5 posts. Post hn:99 is in the warehouse
    but not assigned by this snapshot's topic model, so the api must not show it.
    """
    days = pd.date_range("2026-10-01", periods=4, freq="D", tz="UTC")
    topics = [
        {"topic_id": -1, "label": "outliers", "keywords": ["misc"], "representative_post_ids": []},
        {"topic_id": 0, "label": "diffusion language models", "keywords": ["diffusion", "language", "masked", "denoising"],
         "representative_post_ids": ["arxiv:1", "hn:404"]},  # hn:404 does not exist -> skipped, no crash
        {"topic_id": 1, "label": "small vision language models", "keywords": ["vlm", "vision", "language", "edge"],
         "representative_post_ids": ["hn:1"]},
        {"topic_id": 2, "label": "robot learning", "keywords": ["robot", "rl", "policy"],
         "representative_post_ids": ["arxiv:2"]},
    ]
    trends = {"ranked_by": "lstm", "topics": [
        {"topic_id": 1, "p_grow": 0.81, "volume_7d": 12, "growth_wow": 0.5, "unique_authors_7d": 9, "cross_platform": 1.0},
        {"topic_id": 0, "p_grow": 0.40, "volume_7d": 7, "growth_wow": 0.1, "unique_authors_7d": 6, "cross_platform": 0.0},
        {"topic_id": 2, "p_grow": 0.05, "volume_7d": 3, "growth_wow": -0.2, "unique_authors_7d": 3, "cross_platform": 0.0},
    ]}
    daily = pd.DataFrame([{"topic_id": t, "day": d, "posts": t + i, "unique_authors": i, "hn": i, "arxiv": t, "hf": 0}
                          for t in (0, 1, 2) for i, d in enumerate(days)])
    posts = pd.DataFrame([
        {"post_id": "arxiv:1", "platform": "arxiv", "community": "cs.CL", "text": "Masked diffusion for text",
         "created_at": days[0], "score": 0, "num_comments": 0, "url": "https://arxiv.org/abs/2510.00001"},
        {"post_id": "hn:1", "platform": "hn", "community": "hn/research", "text": "Show HN: tiny VLM on a phone",
         "created_at": days[2], "score": 120, "num_comments": 33, "url": "https://example.org/vlm"},
        {"post_id": "hn:2", "platform": "hn", "community": "hn/web", "text": "VLMs at the edge",
         "created_at": days[3], "score": 15, "num_comments": 4, "url": "https://example.org/edge"},
        {"post_id": "arxiv:2", "platform": "arxiv", "community": "cs.RO", "text": "Policy learning for robots",
         "created_at": days[1], "score": 0, "num_comments": 0, "url": "https://arxiv.org/abs/2510.00002"},
        {"post_id": "hn:99", "platform": "hn", "community": "hn/web", "text": "not assigned by this topic model",
         "created_at": days[1], "score": 1, "num_comments": 0, "url": "https://example.org/x"},
    ])
    doc_topics = pd.DataFrame({"post_id": ["arxiv:1", "hn:1", "hn:2", "arxiv:2"], "topic_id": [0, 1, 1, 2]})

    for stage in ("topics", "trends"):
        (root / stage / SID).mkdir(parents=True)
        (root / stage / "LATEST").write_text(SID + "\n")
        (root / stage / SID / "manifest.json").write_text(json.dumps(
            {"created_at": "2026-10-20T00:00:00Z", "metrics": {"stage": stage}, "code_version": {"git_commit": "test"}}))
    (root / "topics" / SID / "topics.json").write_text(json.dumps(topics))
    doc_topics.to_parquet(root / "topics" / SID / "doc_topics.parquet")
    (root / "trends" / SID / "trends.json").write_text(json.dumps(trends))
    daily.to_parquet(root / "trends" / SID / "topic_daily.parquet")
    (root / "warehouse").mkdir()
    posts.to_parquet(root / "warehouse" / "posts.parquet")
    # rag ran on an empty knowledge base: collection_name None -> retrieve() returns [] without touching ChromaDB
    (root / "rag" / RAG_SID).mkdir(parents=True)
    (root / "rag" / "LATEST").write_text(RAG_SID + "\n")
    (root / "rag" / RAG_SID / "manifest.json").write_text(json.dumps(
        {"created_at": "2026-10-20T00:00:00Z", "params": {"collection_name": None}}))
    return root


def _make_client(monkeypatch, data_root: Path):
    from fastapi.testclient import TestClient

    import api.main as api_main

    # The container's .env may set these; tests must never reach the bucket or call Gemini.
    # GEMINI_MODEL / GOOGLE_CLOUD_PROJECT: the tests assert the code's defaults, not a developer's .env choice.
    for var in ("DATA_BUCKET", "GEMINI_API_KEY", "CHROMA_HOST", "GEMINI_MODEL", "GOOGLE_CLOUD_PROJECT",
                "GOOGLE_CLOUD_LOCATION"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("WATCHLIST_WRITE", "true")  # the default deployment is read-only; tests exercise writes
    monkeypatch.setattr(api_main, "DATA_ROOT", data_root)
    api_main._load.cache_clear()
    api_main._retriever.cache_clear()
    api_main._LATEST_CHECKED.clear()
    api_main.reset_explain_caches()  # precomputed file + live answers are per snapshot, never shared by tests
    from api import hot

    hot.reset_caches()  # hot.json of a snapshot and the Hugging Face trending list are cached in memory too
    api_main.WATCHLIST.clear()
    return TestClient(api_main.app)


@pytest.fixture
def snapshot(tmp_path):
    """Path of a data/ folder holding one complete tiny snapshot (deleted with tmp_path after the test)."""
    return write_snapshot(tmp_path / "data")


@pytest.fixture
def client(monkeypatch, snapshot):
    """TestClient of the real FastAPI app reading the tiny snapshot. Teardown: caches and watchlist are cleared."""
    import api.main as api_main

    c = _make_client(monkeypatch, snapshot)
    yield c
    api_main._load.cache_clear()
    # a test may monkeypatch _retriever with a plain function (no lru_cache)
    if hasattr(api_main._retriever, "cache_clear"):
        api_main._retriever.cache_clear()
    api_main.WATCHLIST.clear()


@pytest.fixture
def empty_client(monkeypatch, tmp_path):
    """TestClient on an empty data/ folder: the state right after `just app` before the pipeline has run."""
    (tmp_path / "empty").mkdir()
    return _make_client(monkeypatch, tmp_path / "empty")
