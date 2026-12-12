# Tests the bundled demo snapshot that `just demo` serves (demo/data/, built by scripts/make_demo_snapshot.py): it must
# be complete and consistent, and the real api must serve the main screens from it with no bucket, no credentials and
# no rag index. Skipped where the repo's demo/ folder is not present (inside the api image).
# Run only this file: cd src/api-service && uv run --locked --with pytest pytest tests/test_demo_snapshot.py
"""The bundled demo snapshot (`just demo`)."""
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from conftest import _make_client

DEMO = Path(__file__).resolve().parents[3] / "demo" / "data"
pytestmark = pytest.mark.skipif(not (DEMO / "trends" / "LATEST").exists(), reason="demo/data/ not in this checkout")


# Every stage points at the same snapshot, the posts and their topics line up, nothing personal is shipped, and the
# folder stays small enough for git.
def test_demo_snapshot_is_consistent_and_small():
    sid = (DEMO / "trends" / "LATEST").read_text().strip()
    for stage in ("raw", "processed", "topics", "trends"):
        assert (DEMO / stage / "LATEST").read_text().strip() == sid
        assert (DEMO / stage / sid / "manifest.json").exists()
    posts = pd.read_parquet(DEMO / "warehouse" / "posts.parquet")
    doc = pd.read_parquet(DEMO / "topics" / sid / "doc_topics.parquet")
    assert set(doc["post_id"]) == set(posts["post_id"]) and posts["post_id"].is_unique
    assert "author_hash" not in posts.columns and posts["text"].str.len().max() <= 400
    topics = json.loads((DEMO / "topics" / sid / "topics.json").read_text())
    reps = {p for t in topics for p in t.get("representative_post_ids", [])}
    assert len(reps - set(posts["post_id"])) <= 0.01 * len(reps)  # the topic pages show their representative posts
    assert sum(f.stat().st_size for f in DEMO.rglob("*") if f.is_file()) < 15 * 2**20


# The real FastAPI app on a copy of the demo snapshot: dashboard, topic page, Explore (exact-phrase search, as the demo
# has no post embeddings) and /api/meta all answer.
@pytest.mark.system
def test_api_serves_the_main_screens_from_the_demo_snapshot(monkeypatch, tmp_path):
    shutil.copytree(DEMO, tmp_path / "data")
    c = _make_client(monkeypatch, tmp_path / "data")
    trends = c.get("/api/trends?limit=5").json()
    assert len(trends["topics"]) == 5 and trends["ranked_by"] == "lstm"
    topic = c.get(f"/api/topics/{trends['topics'][0]['topic_id']}").json()
    assert topic["daily"] and topic["recent_posts"] and topic["representative_posts"]
    found = c.get("/api/posts/search", params={"q": "language model"}).json()
    assert found["matches"]["total"] > 0 and found["weekly"]
    assert c.get("/api/meta").status_code == 200


# The demo also has the "Hot right now" list: self-contained (titles, links, points), for the snapshot's as-of date.
@pytest.mark.system
def test_api_serves_the_hot_list_from_the_demo_snapshot(monkeypatch, tmp_path):
    shutil.copytree(DEMO, tmp_path / "data")
    c = _make_client(monkeypatch, tmp_path / "data")
    asof = c.get("/api/trends?limit=1").json()["asof"]
    hot = c.get("/api/hot?limit=30").json()
    assert hot["available"] is True and hot["asof"] == asof
    assert 10 <= len(hot["topics"]) <= 30
    heats = [t["heat"] for t in hot["topics"]]
    assert heats == sorted(heats, reverse=True)
    for t in hot["topics"]:
        assert t["label"] and t["hn_stories"] + t["hf_articles"] >= 3   # trends.hot.min_items
        assert 1 <= len(t["stories"]) + len(t["articles"]) <= 2          # trends.hot.stories_per_topic
        for s in t["stories"] + t["articles"]:
            assert s["title"] and s["url"].startswith("https://") and s["created_at"][:10] <= asof
