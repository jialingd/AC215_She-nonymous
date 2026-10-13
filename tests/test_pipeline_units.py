"""Unit tests for pure functions in the pipeline (run: make test)."""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
for s in ("preprocessing", "rag", "trends"):
    sys.path.insert(0, str(ROOT / "services" / s / "src"))

from preprocessing.main import clean_text, hash_author, near_duplicates, normalize_hn  # noqa: E402


def test_clean_text_strips_markdown_and_whitespace():
    assert clean_text("**Hello**  [paper](https://arxiv.org/abs/2501.00001)\n\n") == "Hello paper https://arxiv.org/abs/2501.00001"


def test_author_hash_is_stable_and_anonymous():
    a, b = hash_author("alice", "salt"), hash_author("alice", "salt")
    assert a == b and "alice" not in a and len(a) == 16
    assert hash_author("[deleted]", "salt") is None


def test_near_duplicates_detected():
    texts = ["New paper on diffusion language models for text generation with masked denoising steps",
             "New paper on diffusion language models for text generation with masked denoising steps!!",
             "Completely different post about reinforcement learning for robots"]
    assert near_duplicates(texts, 0.9) == {1}


def test_normalize_hn():
    rows = [{"id": "1", "kind": "post", "title": "Show HN: tiny VLM", "text": "<p>It runs on a <i>phone</i></p>",
             "author": "bob", "created_utc": 1760000000, "points": 10, "num_comments": 2,
             "url": "https://arxiv.org/abs/2510.00001", "permalink": "https://news.ycombinator.com/item?id=1"}]
    df = normalize_hn(rows)
    assert df.loc[0, "post_id"] == "hn:1" and df.loc[0, "platform"] == "hn"
    assert "phone" in df.loc[0, "text"] and "<p>" not in df.loc[0, "text"]


def test_chunking_overlap():
    from rag.main import chunk_text

    words = " ".join(f"w{i}" for i in range(250))
    chunks = chunk_text(words, 120, 30)
    assert len(chunks) == 3 and chunks[1].split()[0] == "w90"
    assert chunk_text("short post", 120, 30) == ["short post"]


def test_trend_label_and_precision():
    from trends.main import future_label, precision_at_k

    days = pd.date_range("2026-10-01", periods=14, freq="D", tz="UTC")
    daily = pd.DataFrame({"topic_id": [0] * 14 + [1] * 14, "day": list(days) * 2,
                          "posts": [1] * 7 + [3] * 7 + [2] * 14})
    lab = future_label(daily, days[6], 7, 1.3, 5)
    assert lab[0] == 1 and lab[1] == 0
    assert precision_at_k(pd.Series({0: 2.0, 1: 1.0}), lab, 1) == 1.0
