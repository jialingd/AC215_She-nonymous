"""Unit tests for the preprocessing container (run inside it: `make test`)."""
from preprocessing.main import clean_text, hash_author, near_duplicates, normalize_hn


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
