# Tests ingestion.fresh, the fresh feed of the hot list (this week's posts with today's numbers), and
# hackernews.recent_records, the stateless fetch behind it. No network and no embedding model: Algolia is replaced
# at hackernews._fetch_range, the Hub at huggingface._get_json, the encoder by a function that returns fixed vectors.
# Files are written under pytest's tmp_path; DATA_BUCKET is unset, so nothing is pushed.
# Run only this file: just test -k test_fresh   (no Docker: just test-local -k test_fresh)
"""Fresh feed: which days, which posts, the feed files, failure handling (no network)."""
import json
from datetime import date, datetime, timezone

import numpy as np
import pytest

from ingestion import fresh
from ingestion import main as ing
from ingestion.sources import hackernews as hn
from ingestion.sources import huggingface as hf

TODAY = date(2026, 12, 13)
CONFIG = {
    "ingestion": {
        "fresh": {"enabled": True, "days": 8},
        "hackernews": {"enabled": True, "tiers": {"low_sample_rate": 0.0}},
        "hf_articles": {"enabled": True, "delay_seconds": 0, "community": {"enabled": True, "min_upvotes": 2}},
    },
    "topic_model": {"embedding_backend": "fastembed", "embedding_model": "test-encoder", "embed_max_chars": 300},
}


def fake_embed(posts, topic_cfg):
    """One 4-d row per post; the first value is the length of the text that would be embedded."""
    n = int(topic_cfg.get("embed_max_chars") or 0)
    return np.array([[len(p["text"][:n]), 1, 0, 0] for p in posts], dtype=np.float32)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """Algolia with 5 stories per day (points 2, 10, 20, 50, 300: only the last one is in the day's top 25 %) and a Hub with one
    blog post and two community articles. Every output path points into tmp_path."""
    for mod in (fresh, hn):
        monkeypatch.setattr(mod, "DATA_ROOT", tmp_path, raising=False)
    monkeypatch.setattr(fresh, "stage_dir", lambda stage, sid: _mkdir(tmp_path / stage / sid))
    monkeypatch.setattr(fresh, "write_manifest", lambda m: _write_manifest(tmp_path, m))
    monkeypatch.setattr(fresh, "set_latest", lambda stage, sid: (tmp_path / stage / "LATEST").write_text(sid))
    monkeypatch.delenv("DATA_BUCKET", raising=False)

    class NoModel:
        def scores(self, titles):
            return [None] * len(titles)

    monkeypatch.setattr(hn, "SemanticScorer", lambda *a, **k: NoModel())
    calls = {"hn": [], "hf": []}

    def fetch(start, end, min_points):
        calls["hn"].append((start, end, min_points))
        hits, t = [], start
        while t < end:
            day = datetime.fromtimestamp(t, tz=timezone.utc).date().isoformat()
            for i, points in enumerate((2, 10, 20, 50, 300)):
                hits.append({"objectID": f"{day}-{i}", "created_at_i": t + 3600 * (i + 1), "title": f"New LLM agent {i}",
                             "points": points, "num_comments": i, "author": f"user{i}", "_tags": ["story"],
                             "url": f"https://example.com/{day}/{i}", "story_text": "<p>Some <b>text</b></p>"})
            t += 86400
        return hits

    monkeypatch.setattr(hn, "_fetch_range", fetch)

    def blog(url, day, upvotes, name, kind="user", plan=None):
        d = {"title": f"Title of {url}", "url": url, "publishedAt": f"{day}T10:00:00.000Z", "upvotes": upvotes,
             "upvotes7d": upvotes, "tags": ["agents"], "authorsData": [{"name": name, "type": kind}]}
        if plan:
            d["authorsData"][0]["plan"] = plan
        return d

    hub = {"main": [[blog("/blog/official", "2026-12-10", 40, "huggingface", "org", "enterprise"),
                     blog("/blog/too-old", "2026-11-20", 99, "huggingface", "org")]],
           "community": [[blog("/blog/acme/launch", "2026-12-12", 12, "acme", "org", "plus"),
                          blog("/blog/ann/notes", "2026-12-11", 3, "ann"),
                          blog("/blog/bob/one-vote", "2026-12-11", 1, "bob"),      # below min_upvotes
                          blog("/blog/cy/old", "2026-12-01", 30, "cy")]]}

    def get_json(path, params=None):
        calls["hf"].append(path)
        section, key = ("community", "posts") if path.endswith("/community") else ("main", "allBlogs")
        p = params["p"]
        return {key: hub[section][p] if p < len(hub[section]) else [], "pageIndex": p}

    monkeypatch.setattr(hf, "_get_json", get_json)
    return tmp_path, calls


def _mkdir(p):
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_manifest(root, m):
    from dataclasses import asdict
    (root / m.stage / m.snapshot_id / "manifest.json").write_text(json.dumps(asdict(m), default=str))


def read_feed(root):
    sid = (root / "fresh" / "LATEST").read_text()
    d = root / "fresh" / sid
    posts = [json.loads(line) for line in (d / "posts.jsonl").read_text().splitlines()]
    return posts, np.load(d / "embeddings.npy"), json.loads((d / "manifest.json").read_text())


def test_recent_days_end_today_oldest_first():
    days = fresh.recent_days(TODAY, 8)
    assert days[0] == date(2026, 12, 6) and days[-1] == TODAY and len(days) == 8
    assert fresh.recent_days(TODAY, 1) == [TODAY]


# The stateless fetch: one Algolia range for all the days, today included; the collector's state is not touched.
def test_recent_records_fetch_the_days_now_without_state(world):
    root, calls = world
    days = fresh.recent_days(TODAY, 3)
    records = hn.recent_records(CONFIG["ingestion"]["hackernews"], days)
    start = int(datetime(2026, 12, 11, tzinfo=timezone.utc).timestamp())
    assert calls["hn"] == [(start, start + 3 * 86400, 2)]
    assert len(records) == 3                      # per day the notable story (top 25 %); the others are sampled out
    assert [r["points"] for r in records] == [300, 300, 300]
    assert {r["sample_weight"] for r in records} == {1.0} and all(r["points_pct"] >= 0.75 for r in records)
    assert {r["collected_day"] for r in records} == {"2026-12-11", "2026-12-12", "2026-12-13"}
    assert not (root / "state").exists()          # nothing marked done: the same days are fetched again tomorrow
    assert hn.recent_records(CONFIG["ingestion"]["hackernews"], []) == []


def test_a_story_becomes_a_feed_row_in_warehouse_columns():
    row = fresh.hn_post({"id": "123", "title": "A new LLM", "text": "<p>Ask <a href=\"https://x.ai/p\">here</a></p>",
                         "author": "pg", "created_utc": 1797000000, "points": 321, "points_pct": 0.99,
                         "sample_weight": 1.0, "url": "https://example.com/a", "permalink": "https://news.ycombinator.com/item?id=123"})
    assert row["post_id"] == "hn:123" and row["platform"] == "hn" and row["community"] == "hackernews"
    assert row["score"] == 321 and row["points_pct"] == 0.99 and row["url"].endswith("item?id=123")
    assert row["created_at"] == datetime.fromtimestamp(1797000000, tz=timezone.utc).isoformat()
    assert row["text"].startswith("A new LLM\n") and "https://x.ai/p" in row["text"] and "<" not in row["text"]


@pytest.mark.parametrize("section, kind, plan, community", [
    ("main", "org", "enterprise", "hf/blog"), ("community", "org", "plus", "hf/org"),
    ("community", "org", None, "hf/community"), ("community", "user", None, "hf/community")])
def test_an_article_gets_the_community_preprocessing_would_give(section, kind, plan, community):
    row = fresh.hf_post({"id": "article:acme/x", "section": section, "author": "acme", "author_type": kind,
                         "author_plan": plan, "created_at": "2026-12-12T10:00:00.000Z", "title": "T", "likes": 7,
                         "tags": ["agents"], "url": "https://huggingface.co/blog/acme/x"})
    assert row["community"] == community and row["post_id"] == "hf:article:acme/x" and row["platform"] == "hf_article"
    assert row["score"] == 7 and row["points_pct"] is None and row["sample_weight"] == 1.0
    assert row["created_at"] == "2026-12-12T10:00:00+00:00"  # the Hub's ".000Z" in the feed's one format (like HN rows)


@pytest.mark.integration
def test_run_writes_posts_embeddings_manifest_and_latest(world):
    root, calls = world
    out = fresh.run(CONFIG, today=TODAY, embed_fn=fake_embed)
    posts, emb, manifest = read_feed(root)
    assert out["status"] == "written" and out["posts"] == len(posts) == 11 and out["hn"] == 8 and out["hf_article"] == 3
    assert out["hn_notable"] == 8 and emb.shape == (11, 4) and emb.dtype == np.float32
    # 8 days ending today, in one Hacker News request
    assert len(calls["hn"]) == 1 and (calls["hn"][0][1] - calls["hn"][0][0]) == 8 * 86400
    assert manifest["params"]["asof"] == "2026-12-13" and manifest["params"]["first_day"] == "2026-12-06"
    assert manifest["params"]["embedding_model"] == "test-encoder"
    assert {f["name"]: f["rows"] for f in manifest["files"]} == {"posts.jsonl": 11, "embeddings.npy": 11}
    # articles of the window only, community articles with enough upvotes only
    assert [p["post_id"] for p in posts[8:]] == ["hf:article:official", "hf:article:acme/launch", "hf:article:ann/notes"]
    assert [p["community"] for p in posts[8:]] == ["hf/blog", "hf/org", "hf/community"]
    # the text is embedded (its first 300 characters) but not stored: the feed holds titles, links and numbers
    assert all("text" not in p for p in posts) and emb[0, 0] > 0
    assert set(posts[0]) == {"post_id", "platform", "community", "author", "created_at", "title", "score",
                             "points_pct", "sample_weight", "url"}


@pytest.mark.integration
def test_without_hugging_face_the_feed_is_hacker_news_only(world, monkeypatch, caplog):
    root, _ = world

    def down(path, params=None):
        raise hf.HfApiError("503")

    monkeypatch.setattr(hf, "_get_json", down)
    out = fresh.run(CONFIG, today=TODAY, embed_fn=fake_embed)
    assert out["status"] == "written" and out["hn"] == 8 and out["hf_article"] == 0
    assert "Hacker News only tonight" in caplog.text


@pytest.mark.integration
def test_without_hacker_news_no_feed_is_written(world, monkeypatch):
    root, _ = world

    def down(start, end, min_points):
        raise RuntimeError("API unreachable")

    monkeypatch.setattr(hn, "_fetch_range", down)
    with pytest.raises(RuntimeError):
        fresh.run(CONFIG, today=TODAY, embed_fn=fake_embed)
    assert not (root / "fresh").exists()


def test_disabled_in_the_config_does_nothing(world):
    root, calls = world
    cfg = {**CONFIG, "ingestion": {**CONFIG["ingestion"], "fresh": {"enabled": False}}}
    assert fresh.run(cfg, today=TODAY, embed_fn=fake_embed) == {"status": "disabled"}
    assert calls == {"hn": [], "hf": []} and not (root / "fresh").exists()


def test_a_wrong_number_of_embeddings_writes_nothing(world):
    root, _ = world
    with pytest.raises(ValueError, match="11 posts but 2 embeddings"):
        fresh.run(CONFIG, today=TODAY, embed_fn=lambda posts, cfg: np.zeros((2, 4), dtype=np.float32))
    assert not (root / "fresh").exists()


# The nightly run: the fresh feed comes after the raw snapshot, and its failure does not fail the collection.
@pytest.mark.integration
def test_ingestion_run_survives_a_failing_fresh_feed(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(ing.remote, "pull", lambda *a, **kw: 0)
    monkeypatch.setattr(ing.remote, "push", lambda *a, **kw: 0)
    monkeypatch.setattr(ing, "load_config", lambda: {"ingestion": {"mode": "auto"}})
    monkeypatch.setattr(ing, "SOURCES", {})
    monkeypatch.setattr(ing, "stage_dir", lambda stage, sid: _mkdir(tmp_path / stage / sid))
    monkeypatch.setattr(ing, "write_manifest", lambda m: None)
    monkeypatch.setattr(ing, "set_latest", lambda stage, sid: None)
    called = []

    def boom(config):
        called.append(config)
        raise RuntimeError("API unreachable")

    monkeypatch.setattr(fresh, "run", boom)
    ing.main()                                    # no exception
    assert called == [{"ingestion": {"mode": "auto"}}]
    assert "fresh feed not written (RuntimeError: API unreachable)" in caplog.text
