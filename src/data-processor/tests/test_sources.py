"""Normalizers for arXiv, Hugging Face and Google Trends."""
import pandas as pd

from preprocessing.sources import POST_COLUMNS, normalize_arxiv, normalize_google_trends, normalize_huggingface


def test_normalize_arxiv():
    df = normalize_arxiv([{"id": "2510.00001", "title": "Diffusion LMs", "abstract": "We study masked diffusion.",
                           "authors": ["Ada", "Bob"], "primary_category": "cs.CL", "published": "2026-10-01T12:00:00Z",
                           "url": "https://arxiv.org/abs/2510.00001"}])
    assert list(df.columns) == POST_COLUMNS
    r = df.iloc[0]
    assert r.post_id == "arxiv:2510.00001" and r.platform == "arxiv" and r.community == "cs.CL"
    assert r.author_raw == "Ada" and "masked diffusion" in r.text and r.created_at.year == 2026


def test_normalize_hf():
    h = normalize_huggingface([{"id": "model:org/tiny-vlm", "kind": "model", "title": "org/tiny-vlm",
                                "text": "A small VLM", "author": "org", "created_at": "2026-10-03",
                                "likes": 12, "downloads": 900, "tags": ["image-text-to-text"], "url": "u"}])
    assert h.iloc[0].platform == "hf" and h.iloc[0].score == 12 and "image-text-to-text" in h.iloc[0].text


def test_empty_sources_give_empty_frames():
    for f in (normalize_arxiv, normalize_huggingface):
        assert f([]).empty


def test_google_trends_dedup_and_clip():
    g = normalize_google_trends([
        {"keyword": " Mamba Model", "date": "2026-10-01", "interest": 40, "geo": ""},
        {"keyword": "mamba model", "date": "2026-10-01", "interest": 140, "geo": ""},
        {"keyword": "mamba model", "date": "2026-10-02", "interest": 30, "geo": ""},
    ])
    assert len(g) == 2 and g.iloc[0].interest == 100 and g.iloc[0].keyword == "mamba model"
    assert isinstance(g.iloc[0].date, pd.Timestamp)
