# Tests the cleaning helpers of preprocessing.main (text cleaning, author hashing, near-duplicates, HN rows).
# Pure functions on in-memory data: no files, no network, no bucket.
# Run only this file: just test -k test_preprocessing   (no Docker: just test-local -k test_preprocessing)
"""Unit tests for the preprocessing container (run inside it: `just test`)."""
import pytest

from preprocessing.main import clean_text, hash_author, near_duplicates, normalize_hn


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
