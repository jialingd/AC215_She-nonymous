# Tests the cleaning helpers of preprocessing.main (text cleaning, author hashing, near-duplicates, HN rows).
# Pure functions on in-memory data: no files, no network, no bucket.
# Run only this file: just test -k test_preprocessing   (no Docker: just test-local -k test_preprocessing)
"""Unit tests for the preprocessing container (run inside it: `just test`)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from preprocessing.main import (apply_engagement_updates, clean_text, hash_author, near_duplicates, normalize_hn,
                                normalize_hn_engagement)


# Markdown emphasis is removed, links become 'text url', HTML entities are decoded, whitespace is collapsed.
@pytest.mark.parametrize("raw, expected", [
    ("**Hello** [paper](https://arxiv.org/abs/2501.00001)\n\n", "Hello paper https://arxiv.org/abs/2501.00001"),
    ("  many   spaces\tand\nnewlines  ", "many spaces and newlines"),
    ("AT&amp;T &gt; 3", "AT&T 3"),    # entities decoded first; the '>' is then removed like a quote marker
    ("# Title\n> quoted `code`", "Title quoted code"),
    ("", ""),
    (None, ""),                        # missing text does not crash
], ids=["markdown_link", "whitespace", "html_entities", "heading_quote_code", "empty", "none"])
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


# Author names are replaced by a stable salted 16-char hash; '[deleted]' becomes None.
def test_author_hash_is_stable_and_anonymous():
    a, b = hash_author("alice", "salt"), hash_author("alice", "salt")
    assert a == b and "alice" not in a and len(a) == 16
    assert hash_author("[deleted]", "salt") is None


# The salt matters: the same name with another salt (or another name with the same salt) gives another hash.
@pytest.mark.parametrize("name, salt", [("alice", "other-salt"), ("bob", "salt")])
def test_author_hash_differs(name, salt):
    assert hash_author(name, salt) != hash_author("alice", "salt")


# A near-copy of an earlier post (Jaccard >= 0.9) is flagged for dropping; the original and unrelated posts are kept.
def test_near_duplicates_detected():
    texts = ["New paper on diffusion language models for text generation with masked denoising steps",
             "New paper on diffusion language models for text generation with masked denoising steps!!",
             "Completely different post about reinforcement learning for robots"]
    assert near_duplicates(texts, 0.9) == {1}


# Raw HN records map to the warehouse schema (hn:<id>, platform hn) with HTML tags stripped from the text.
def test_normalize_hn():
    rows = [{"id": "1", "kind": "post", "title": "Show HN: tiny VLM", "text": "<p>It runs on a <i>phone</i></p>",
             "author": "bob", "created_utc": 1760000000, "points": 10, "num_comments": 2,
             "url": "https://arxiv.org/abs/2510.00001", "permalink": "https://news.ycombinator.com/item?id=1"}]
    df = normalize_hn(rows)
    assert df.loc[0, "post_id"] == "hn:1" and df.loc[0, "platform"] == "hn"
    assert "phone" in df.loc[0, "text"] and "<p>" not in df.loc[0, "text"]


# The T-30 engagement refresh overwrites points / comments of stories already in the warehouse; unknown ids
# (stories not kept at T-7) are ignored, so no row is added and every count stays the same.
def test_engagement_refresh_updates_only_known_stories():
    wh = pd.DataFrame({"post_id": ["hn:1", "hn:2", "arxiv:x"], "platform": ["hn", "hn", "arxiv"],
                       "score": [10, 20, 0], "num_comments": [1, 2, 0], "sample_weight": [1.0, 5.0, 1.0]})
    upd = normalize_hn_engagement([{"id": "1", "points": 15, "num_comments": 7},
                                   {"id": "9", "points": 500, "num_comments": 80},   # not in the warehouse
                                   {"id": "1", "points": 16, "num_comments": 8}])    # duplicate: last one wins
    out, n = apply_engagement_updates(wh, upd)
    assert n == 1 and len(out) == len(wh)
    assert out.set_index("post_id").loc["hn:1", ["score", "num_comments"]].tolist() == [16, 8]
    pd.testing.assert_frame_equal(out.drop(index=0), wh.drop(index=0))  # everything else unchanged
    assert apply_engagement_updates(wh, normalize_hn_engagement([]))[1] == 0


def _run_preprocessing(root: Path, sid: str) -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("DATA_BUCKET", "AUTHOR_HASH_SALT_SECRET")}
    env.update(DATA_ROOT=str(root), SNAPSHOT_ID=sid, REQUIRE_SECRETS="0")
    subprocess.run([sys.executable, "-m", "preprocessing.main"], cwd=Path(__file__).resolve().parents[1],
                   env=env, check=True, capture_output=True)


def _write(root: Path, sid: str, name: str, rows: list[dict]) -> None:
    d = root / "raw" / sid
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "manifest.json").write_text(json.dumps({"stage": "raw", "snapshot_id": sid, "files": []}))


def _story(i: str, points: int) -> dict:
    return {"id": i, "kind": "post", "title": f"Story {i}: a new open-weight language model for code generation",
            "text": "", "author": f"user{i}", "created_utc": 1790000000 + int(i), "points": points,
            "num_comments": 1, "url": f"https://example.com/{i}", "permalink": f"https://news.ycombinator.com/item?id={i}"}


# Whole stage on disk (DATA_ROOT in tmp_path, no bucket): a snapshot with only an engagement refresh still updates
# the warehouse, and a normal snapshot applies its refresh after merging the new posts.
@pytest.mark.integration
def test_refresh_only_and_mixed_snapshots_update_the_warehouse(tmp_path):
    wh_path = tmp_path / "warehouse" / "posts.parquet"
    _write(tmp_path, "S1", "hackernews.jsonl", [_story("1", 10), _story("2", 20)])
    _run_preprocessing(tmp_path, "S1")
    assert pd.read_parquet(wh_path).set_index("post_id")["score"].to_dict() == {"hn:1": 10, "hn:2": 20}

    _write(tmp_path, "S2", "hackernews_engagement.jsonl", [{"id": "1", "points": 99, "num_comments": 9},
                                                           {"id": "7", "points": 5, "num_comments": 0}])
    _run_preprocessing(tmp_path, "S2")
    wh = pd.read_parquet(wh_path).set_index("post_id")
    assert wh["score"].to_dict() == {"hn:1": 99, "hn:2": 20} and wh.loc["hn:1", "num_comments"] == 9
    assert json.loads((tmp_path / "processed" / "S2" / "manifest.json").read_text())["metrics"][
        "engagement_refreshed"] == 1

    _write(tmp_path, "S3", "hackernews.jsonl", [_story("3", 4)])
    _write(tmp_path, "S3", "hackernews_engagement.jsonl", [{"id": "2", "points": 42, "num_comments": 3}])
    _run_preprocessing(tmp_path, "S3")
    assert pd.read_parquet(wh_path).set_index("post_id")["score"].to_dict() == {"hn:1": 99, "hn:2": 42, "hn:3": 4}
