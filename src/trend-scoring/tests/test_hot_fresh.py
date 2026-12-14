# Tests the nightly fresh hot list: what trends/hot.py saves for it at a retrain (hot_model.npz), scoring a week of
# fresh posts against those topics (build_hot with centroids + usual), and trends/hot_fresh.py end to end on files
# under pytest's tmp_path (DATA_BUCKET unset: the "bucket" calls do nothing). No network.
# Run only this file: just test -k test_hot_fresh   (no Docker: just test-local -k test_hot_fresh)
"""Fresh hot list: the saved topics, scoring fresh posts, the nightly step and the cases where it must do nothing."""
import json
import logging

import numpy as np
import pandas as pd
import pytest
from test_hot import ASOF, AXES, CFG, history, make, topic_of

from trends import hot, hot_fresh

TODAY = pd.Timestamp("2026-12-13", tz="UTC")
SID, FEED = "20261211T033011Z-497cce", "20261213T033500Z-abc123"


def retrain(tmp_path, rows=None):
    """A retrain on the warehouse as of ASOF: hot.json + hot_model.npz in tmp_path/trends/<SID>."""
    rows = rows or history() + [("agents", "hn", a, 100, {}) for a in (1, 2, 8, 9, 15, 16)]
    docs, emb = make(rows)
    out = tmp_path / "trends" / SID
    out.mkdir(parents=True)
    np.save(out / "embeddings.npy", emb)
    payload = hot.write_hot_file(out, docs, docs["post_id"].to_numpy(), out / "embeddings.npy", ASOF, CFG,
                                 logging.getLogger("test"))
    return payload, out


def feed(tmp_path, posts, vectors, asof="2026-12-13", feed_id=FEED):
    d = tmp_path / "fresh" / feed_id
    d.mkdir(parents=True)
    (d / "posts.jsonl").write_text("\n".join(json.dumps(p) for p in posts) + "\n")
    np.save(d / "embeddings.npy", np.asarray(vectors, dtype=np.float32))
    (d / "manifest.json").write_text(json.dumps({"params": {"asof": asof}}))
    (tmp_path / "fresh" / "LATEST").write_text(feed_id)
    return d


def story(i, topic, day, points=100, pct=0.9, **extra):
    v = np.zeros(8)
    v[AXES[topic]] = 1.0
    post = {"post_id": f"hn:{i}", "platform": "hn", "community": "hackernews", "author": f"user{i}",
            "created_at": f"{day}T10:00:00+00:00", "title": f"{topic} news number {i}", "score": points,
            "points_pct": pct, "sample_weight": 1.0, "url": f"https://news.ycombinator.com/item?id={i}", **extra}
    return post, v


@pytest.fixture
def root(tmp_path, monkeypatch):
    import rp_common.versioning as versioning

    monkeypatch.delenv("DATA_BUCKET", raising=False)
    monkeypatch.delenv("SNAPSHOT_ID", raising=False)
    monkeypatch.setattr(hot_fresh, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(versioning, "DATA_ROOT", tmp_path)
    monkeypatch.setattr(hot_fresh.remote, "pull_latest",
                        lambda stage, root=None: (tmp_path / stage / "LATEST").read_text().strip()
                        if (tmp_path / stage / "LATEST").exists() else None)
    return tmp_path


# ------------------------------------------------------------------ what a retrain saves for the nightly list
def test_retrain_saves_the_topics_next_to_hot_json(tmp_path):
    payload, out = retrain(tmp_path)
    with np.load(out / hot.MODEL_FILE) as z:
        centroids, usual = z["centroids"], z["usual"]
    assert centroids.shape == (payload["n_topics"], 8) and centroids.dtype == np.float32
    assert np.allclose(np.linalg.norm(centroids, axis=1), 1.0, atol=1e-5)          # unit length: cosine = dot
    assert usual.shape == (payload["n_topics"],)
    # agents: 2 notable stories (0.9 each) in each of the two weeks before -> usual weekly heat 1.8; others 0
    agents = topic_of(payload, "agents")["hot_topic_id"]
    assert usual[agents] == pytest.approx(1.8) and sorted(usual)[:2] == [0.0, 0.0]


def test_no_model_file_when_there_is_no_hot_list(tmp_path):
    docs, emb = make(history(n=1))                                                  # too few posts to cluster
    np.save(tmp_path / "embeddings.npy", emb)
    payload = hot.write_hot_file(tmp_path, docs, docs["post_id"].to_numpy(), tmp_path / "embeddings.npy", ASOF, CFG,
                                 logging.getLogger("test"))
    assert payload["topics"] == [] and not (tmp_path / hot.MODEL_FILE).exists()


# --------------------------------------------------------------------- scoring a week of fresh posts
def test_fresh_posts_are_ranked_in_the_saved_topics_with_the_saved_usual(tmp_path):
    _, out = retrain(tmp_path)
    with np.load(out / hot.MODEL_FILE) as z:
        centroids, usual = z["centroids"], z["usual"]
    posts, vectors = zip(*[story(i, "agents", d) for i, d in enumerate(["2026-12-13", "2026-12-12", "2026-12-08", "2026-12-07"])]
                         + [story(10, "robots", "2026-12-12", pct=0.8), story(11, "policy", "2026-12-06")])
    docs = hot_fresh.to_docs(pd.DataFrame(posts))
    payload = hot.build_hot(docs, np.array(vectors, dtype=np.float32), TODAY, CFG, centroids=centroids, usual=usual)
    assert payload["asof"] == "2026-12-13" and payload["n_topics"] == len(centroids)
    assert [t["hn_stories"] for t in payload["topics"]] == [4, 1]     # 2026-12-06 is outside the 7 days up to today
    first = payload["topics"][0]
    assert first["heat"] == 3.6 and first["vs_usual"] == 2.0          # 3.6 this week / 1.8 usually
    assert first["label"].startswith("agents")                        # labels from this week's titles
    assert payload["topics"][1]["vs_usual"] is None                   # robots had no heat in the weeks before
    assert first["stories"][0]["url"].startswith("https://news.ycombinator.com/")


def test_a_handful_of_fresh_posts_is_enough_and_none_is_an_empty_list(tmp_path):
    _, out = retrain(tmp_path)
    with np.load(out / hot.MODEL_FILE) as z:
        centroids, usual = z["centroids"], z["usual"]
    post, v = story(1, "agents", "2026-12-13")
    one = hot.build_hot(hot_fresh.to_docs(pd.DataFrame([post])), np.array([v], dtype=np.float32), TODAY, CFG,
                        centroids=centroids, usual=usual)
    assert len(one["topics"]) == 1 and "note" not in one              # no "not enough posts": nothing is clustered
    none = hot.build_hot(hot_fresh.to_docs(pd.DataFrame(columns=["post_id"])), np.zeros((0, 8), dtype=np.float32),
                         TODAY, CFG, centroids=centroids, usual=usual)
    assert none["topics"] == [] and "note" in none


def test_to_docs_hashes_the_author_and_fills_missing_columns():
    docs = hot_fresh.to_docs(pd.DataFrame([{"post_id": "hn:1", "platform": "hn", "author": "pg", "title": "T"},
                                           {"post_id": "hf:2", "platform": "hf_article", "author": None, "title": "U"}]))
    assert list(docs.columns) == hot.NEEDED and "author" not in docs
    assert len(docs["author_hash"][0]) == 16 and docs["author_hash"][0] != "pg"
    assert docs["author_hash"].notna().tolist() == [True, False]      # no author: no key (not the hash of "None")
    assert docs["points_pct"].isna().all()


# Found by running the two modules together: Hacker News rows carry "+00:00", Hugging Face's own ".000Z".
def test_to_docs_reads_both_spellings_of_a_timestamp():
    docs = hot_fresh.to_docs(pd.DataFrame([
        {"post_id": "hn:1", "platform": "hn", "created_at": "2026-12-06T05:00:00+00:00"},
        {"post_id": "hf:2", "platform": "hf_article", "created_at": "2026-12-10T10:00:00.000Z"}]))
    assert [str(t) for t in docs["created_at"]] == ["2026-12-06 05:00:00+00:00", "2026-12-10 10:00:00+00:00"]


# ------------------------------------------------------------------------------------- the nightly step
@pytest.mark.integration
def test_run_writes_the_fresh_list_and_moves_latest(root):
    retrain(root)
    (root / "trends" / "LATEST").write_text(SID)
    posts, vectors = zip(*[story(i, "agents", "2026-12-12") for i in range(3)], story(9, "robots", "2026-12-13"))
    feed(root, posts, vectors)
    out = hot_fresh.run(CFG)
    assert out == {"status": "written", "trends_snapshot": SID, "fresh_snapshot": FEED, "asof": "2026-12-13", "topics": 2}
    assert (root / "hot" / "LATEST").read_text().strip() == FEED
    payload = json.loads((root / "hot" / FEED / "hot.json").read_text())
    assert payload["fresh"] is True and payload["trends_snapshot"] == SID and payload["fresh_snapshot"] == FEED
    assert payload["asof"] == "2026-12-13" and payload["generated_at"] and payload["version"] == hot.HOT_VERSION
    assert [t["hn_stories"] for t in payload["topics"]] == [3, 1]
    assert "user0" not in json.dumps(payload)                         # author names never reach the list
    manifest = json.loads((root / "hot" / FEED / "manifest.json").read_text())
    assert manifest["stage"] == "hot" and manifest["params"]["trends_snapshot"] == SID
    assert [p["stage"] for p in manifest["parents"]] == ["trends", "fresh"] and manifest["metrics"]["topics"] == 2


# The cases where the step must leave the api's list alone: each is a status, never an exception.
@pytest.mark.integration
def test_run_does_nothing_without_a_model_a_feed_or_a_matching_encoder(root, caplog):
    assert hot_fresh.run(CFG)["status"] == "no_input"                 # nothing in the store at all
    (root / "trends" / SID).mkdir(parents=True)
    (root / "trends" / "LATEST").write_text(SID)
    posts, vectors = zip(story(1, "agents", "2026-12-13"))
    feed(root, posts, vectors)
    assert hot_fresh.run(CFG) == {"status": "no_model", "trends_snapshot": SID}   # a snapshot from before this step
    assert "until the next retrain" in caplog.text
    np.savez_compressed(root / "trends" / SID / hot.MODEL_FILE, centroids=np.eye(3, 384, dtype=np.float32),
                        usual=np.zeros(3, dtype=np.float32))
    assert hot_fresh.run(CFG)["status"] == "model_mismatch"           # 8-d feed, 384-d topics
    assert not (root / "hot").exists()
    assert hot_fresh.run({**CFG, "enabled": False}) == {"status": "disabled"}


def test_main_reports_an_unexpected_error_as_a_failed_step(root, monkeypatch):
    def boom(cfg=None):
        raise OSError("disk full")

    monkeypatch.setattr(hot_fresh, "run", boom)
    assert hot_fresh.main() == 1
    monkeypatch.setattr(hot_fresh, "run", lambda cfg=None: {"status": "no_input"})
    assert hot_fresh.main() == 0
