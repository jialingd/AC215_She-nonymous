# Tests the arXiv and Hugging Face normalizers in preprocessing.sources (raw records -> warehouse rows).
# Pure functions on in-memory records: no files, no network, no bucket.
# Run only this file: just test -k test_sources   (no Docker: just test-local -k test_sources)
"""Normalizers for arXiv and Hugging Face."""
from preprocessing.sources import POST_COLUMNS, normalize_arxiv, normalize_hf_articles, normalize_huggingface


# An arXiv record maps to POST_COLUMNS: id arxiv:<id>, community = primary category, first author, parsed date.
def test_normalize_arxiv():
    df = normalize_arxiv([{"id": "2510.00001", "title": "Diffusion LMs", "abstract": "We study masked diffusion.",
                           "authors": ["Ada", "Bob"], "primary_category": "cs.CL", "published": "2026-10-01T12:00:00Z",
                           "url": "https://arxiv.org/abs/2510.00001"}])
    assert list(df.columns) == POST_COLUMNS
    r = df.iloc[0]
    assert r.post_id == "arxiv:2510.00001" and r.platform == "arxiv" and r.community == "cs.CL"
    assert r.author_raw == "Ada" and "masked diffusion" in r.text and r.created_at.year == 2026


# A Hub record becomes an 'hf' row whose score is the like count and whose text includes the tags.
def test_normalize_hf():
    h = normalize_huggingface([{"id": "model:org/tiny-vlm", "kind": "model", "title": "org/tiny-vlm",
                                "text": "A small VLM", "author": "org", "created_at": "2026-10-03",
                                "likes": 12, "downloads": 900, "tags": ["image-text-to-text"], "url": "u"}])
    assert h.iloc[0].platform == "hf" and h.iloc[0].score == 12 and "image-text-to-text" in h.iloc[0].text


# A source with no rows gives an empty frame instead of an error.
def test_empty_sources_give_empty_frames():
    for f in (normalize_arxiv, normalize_huggingface, normalize_hf_articles):
        assert f([]).empty


# A blog post becomes an 'hf_article' row (not 'hf', which trends counts as Daily Papers): score = upvotes,
# community from the section, and the text is long enough for min_chars even with a short title.
def test_normalize_hf_articles():
    a = normalize_hf_articles([
        {"id": "article:Arm/edge-ai-in-wonderland", "kind": "article", "section": "main",
         "title": "Edge AI in wonderland", "text": "", "author": "Arm", "created_at": "2026-11-30T11:16:32.852Z",
         "likes": 12, "likes_7d": 12, "tags": [], "url": "https://huggingface.co/blog/Arm/edge-ai-in-wonderland"},
        {"id": "article:u/x", "kind": "article", "section": "community", "title": "A post", "text": "",
         "author": "u", "created_at": "2026-11-20T00:00:00.000Z", "likes": 3, "tags": ["cv"], "url": "u"},
        # community section: an organisation with a paid plan -> hf/org; a free organisation and a user stay hf/community
        {"id": "article:nvidia/y", "kind": "article", "section": "community", "title": "NVIDIA post", "author": "nvidia",
         "author_type": "org", "author_plan": "plus", "created_at": "2026-11-20T00:00:00.000Z", "likes": 30, "url": "u2"},
        {"id": "article:lab/z", "kind": "article", "section": "community", "title": "Free org post", "author": "lab",
         "author_type": "org", "author_plan": None, "created_at": "2026-11-20T00:00:00.000Z", "likes": 4, "url": "u3"},
        {"id": "article:pro/w", "kind": "article", "section": "community", "title": "User post", "author": "pro",
         "author_type": "user", "author_plan": "team", "created_at": "2026-11-20T00:00:00.000Z", "likes": 4, "url": "u4"},
        # main section stays hf/blog whatever the plan
        {"id": "article:ibm/v", "kind": "article", "section": "main", "title": "IBM post", "author": "ibm",
         "author_type": "org", "author_plan": "enterprise", "created_at": "2026-11-20T00:00:00.000Z", "likes": 9,
         "url": "u5"}])
    assert list(a.columns) == POST_COLUMNS
    r = a.iloc[0]
    assert r.post_id == "hf:article:Arm/edge-ai-in-wonderland" and r.platform == "hf_article" and r.score == 12
    assert a.community.tolist() == ["hf/blog", "hf/community", "hf/org", "hf/community", "hf/community", "hf/blog"]
    assert r.text.startswith("Edge AI in wonderland") and len(r.text) >= 40 and "cv" in a.iloc[1].text
