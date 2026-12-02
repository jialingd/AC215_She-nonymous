"""Per-source normalizers: raw records (the contract in src/data-collector/ingestion/sources/)
-> the unified posts schema used by every later stage.

Each normalizer returns the columns
    post_id, platform, kind, community, author_raw, created_at, title, text,
    score, num_comments, url
Cleaning, filtering, dedup and author hashing happen afterwards in main.py for all sources alike.
"""

from __future__ import annotations

import pandas as pd

POST_COLUMNS = [
    "post_id", "platform", "kind", "community", "author_raw", "created_at", "title", "text",
    "score", "num_comments", "url",
]
# platform value per source; also the per-platform count columns in trends/topic_daily.parquet
PLATFORMS = ("hn", "arxiv", "hf")


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=POST_COLUMNS)


def _int(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df:
        return pd.Series(0, index=df.index, dtype=int)
    return pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)


def _str(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df:
        return pd.Series("", index=df.index, dtype=object)
    return df[col].fillna("").astype(str)


def _first(v):
    if isinstance(v, (list, tuple)) and v:
        return v[0]
    return v if isinstance(v, str) and v else None


def normalize_arxiv(rows: list[dict]) -> pd.DataFrame:
    """One row per paper. community = primary arXiv category; the text is title + abstract."""
    df = pd.DataFrame(rows)
    if df.empty:
        return _empty()
    return pd.DataFrame({
        # Same id scheme main.py relies on to drop HF daily papers that duplicate an arXiv paper (hf:paper:<arxiv id>).
        "post_id": "arxiv:" + df["id"].astype(str),
        "platform": "arxiv",
        "kind": "paper",
        "community": _str(df, "primary_category").replace("", "arxiv"),
        # First author only: one author per post, as for HN / HF, for the unique-author signal (hashed in main.py).
        "author_raw": df["authors"].map(_first) if "authors" in df else None,
        # errors="coerce": an unparsable date becomes NaT and is rejected as bad_timestamp by validate(), not a crash.
        "created_at": pd.to_datetime(df["published"], utc=True, errors="coerce"),
        "title": _str(df, "title"),
        "text": (_str(df, "title") + "\n" + _str(df, "abstract")).str.strip(),
        # arXiv has no engagement numbers; popularity signals come from HN / HF.
        "score": 0,
        "num_comments": 0,
        "url": _str(df, "url"),
    })


def normalize_huggingface(rows: list[dict]) -> pd.DataFrame:
    """Models, datasets and daily papers from the Hugging Face Hub. community = hf/<kind>."""
    df = pd.DataFrame(rows)
    if df.empty:
        return _empty()
    tags = df["tags"].map(lambda t: " ".join(t) if isinstance(t, (list, tuple)) else "") if "tags" in df else ""
    return pd.DataFrame({
        "post_id": "hf:" + df["id"].astype(str),
        "platform": "hf",
        "kind": _str(df, "kind").replace("", "model"),
        "community": "hf/" + _str(df, "kind").replace("", "model"),
        "author_raw": df["author"] if "author" in df else None,
        # For daily papers this is the day the paper hit the HF feed, not its arXiv date (see the collector README).
        "created_at": pd.to_datetime(df["created_at"], utc=True, errors="coerce"),
        "title": _str(df, "title"),
        "text": (_str(df, "title") + "\n" + _str(df, "text") + "\n" + tags).str.strip(),
        "score": _int(df, "likes"),
        "num_comments": 0,
        "url": _str(df, "url"),
    })



# Hugging Face organisation plans that count as "paid" (the collector's author_plan field)
HF_PAID_PLANS = ("enterprise", "team", "plus")


def normalize_hf_articles(rows: list[dict]) -> pd.DataFrame:
    """Hugging Face blog posts and community articles. platform = hf_article (not "hf": trends counts "hf" rows as
    the Daily Papers attention signal).

    community says who published it, the only place the warehouse schema has for that:
        hf/blog       the main section: Hugging Face's own posts and promoted organisation articles
        hf/org        community section, by an organisation with a paid plan (enterprise / team / plus)
        hf/community  community section, everyone else (users, organisations without a paid plan)
    The per-author burst limit planned for trends applies to hf/community only."""
    df = pd.DataFrame(rows)
    if df.empty:
        return _empty()
    tags = df["tags"].map(lambda t: " ".join(t) if isinstance(t, (list, tuple)) else "") if "tags" in df else ""
    section = _str(df, "section").replace("", "main")
    paid_org = (_str(df, "author_type") == "org") & _str(df, "author_plan").str.lower().isin(HF_PAID_PLANS)
    community = section.replace("main", "blog").where(section == "main", "community")
    community = community.where((section == "main") | ~paid_org, "org")
    return pd.DataFrame({
        "post_id": "hf:" + df["id"].astype(str),
        "platform": "hf_article",
        "kind": "article",
        "community": "hf/" + community,
        "author_raw": df["author"] if "author" in df else None,
        "created_at": pd.to_datetime(df["created_at"], utc=True, errors="coerce"),
        "title": _str(df, "title"),
        # Title + article body (empty until the collector fetches it) + tags + url, like HN stories (title + url):
        # a title alone is often shorter than preprocessing.min_chars.
        "text": (_str(df, "title") + "\n" + _str(df, "text") + "\n" + tags + " " + _str(df, "url")).str.strip(),
        "score": _int(df, "likes"),
        "num_comments": 0,
        "url": _str(df, "url"),
    })
