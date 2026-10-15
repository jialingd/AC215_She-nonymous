"""Per-source normalizers: raw records (the contract in services/ingestion/src/ingestion/sources/)
-> the unified posts schema used by every later stage.

Each normalizer returns the columns
    post_id, platform, kind, community, author_raw, created_at, title, text,
    score, num_comments, url, synthetic, synthetic_topic
Cleaning, filtering, dedup and author hashing happen afterwards in main.py for all sources alike.

Google Trends is a keyword x day time series, not documents, so it gets its own table.
"""

from __future__ import annotations

import pandas as pd

POST_COLUMNS = [
    "post_id", "platform", "kind", "community", "author_raw", "created_at", "title", "text",
    "score", "num_comments", "url", "synthetic", "synthetic_topic",
]
# platform value per source; also the per-platform count columns in trends/topic_daily.parquet
PLATFORMS = ("hn", "arxiv", "kaggle", "hf")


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


def _common(df: pd.DataFrame) -> dict:
    return {
        "synthetic": df["synthetic"].fillna(False).astype(bool) if "synthetic" in df else False,
        "synthetic_topic": df["_true_topic"] if "_true_topic" in df else None,
    }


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
        "post_id": "arxiv:" + df["id"].astype(str),
        "platform": "arxiv",
        "kind": "paper",
        "community": _str(df, "primary_category").replace("", "arxiv"),
        "author_raw": df["authors"].map(_first) if "authors" in df else None,
        "created_at": pd.to_datetime(df["published"], utc=True, errors="coerce"),
        "title": _str(df, "title"),
        "text": (_str(df, "title") + "\n" + _str(df, "abstract")).str.strip(),
        "score": 0,
        "num_comments": 0,
        "url": _str(df, "url"),
        **_common(df),
    })


def normalize_kaggle(rows: list[dict]) -> pd.DataFrame:
    """Datasets, competitions, notebooks and forum topics from Meta Kaggle. community = kaggle/<kind>."""
    df = pd.DataFrame(rows)
    if df.empty:
        return _empty()
    return pd.DataFrame({
        "post_id": "kaggle:" + df["id"].astype(str),
        "platform": "kaggle",
        "kind": _str(df, "kind").replace("", "dataset"),
        "community": "kaggle/" + _str(df, "kind").replace("", "dataset"),
        "author_raw": df["author"] if "author" in df else None,
        "created_at": pd.to_datetime(df["created_at"], utc=True, errors="coerce"),
        "title": _str(df, "title"),
        "text": (_str(df, "title") + "\n" + _str(df, "text")).str.strip(),
        "score": _int(df, "votes"),
        "num_comments": _int(df, "comments"),
        "url": _str(df, "url"),
        **_common(df),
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
        "created_at": pd.to_datetime(df["created_at"], utc=True, errors="coerce"),
        "title": _str(df, "title"),
        "text": (_str(df, "title") + "\n" + _str(df, "text") + "\n" + tags).str.strip(),
        "score": _int(df, "likes"),
        "num_comments": 0,
        "url": _str(df, "url"),
        **_common(df),
    })


def normalize_google_trends(rows: list[dict]) -> pd.DataFrame:
    """keyword x day interest table: keyword, date, interest, geo, timeframe, synthetic."""
    cols = ["keyword", "date", "interest", "geo", "timeframe", "synthetic"]
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame({
        "keyword": _str(df, "keyword").str.lower().str.strip(),
        "date": pd.to_datetime(df["date"], utc=True, errors="coerce").dt.floor("D"),
        "interest": _int(df, "interest").clip(0, 100),
        "geo": _str(df, "geo"),
        "timeframe": _str(df, "timeframe"),
        "synthetic": df["synthetic"].fillna(False).astype(bool) if "synthetic" in df else False,
    })
    out = out.dropna(subset=["date"])
    out = out[out["keyword"] != ""]
    # one value per keyword/day/geo (keep the last request, e.g. a re-run)
    return out.drop_duplicates(["keyword", "date", "geo"], keep="last").sort_values(["keyword", "date"]).reset_index(drop=True)
