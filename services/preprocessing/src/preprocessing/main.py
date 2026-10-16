"""Preprocessing container: raw snapshot -> clean, unified, deduplicated posts table.

Input : data/raw/<snapshot_id>/{hackernews,arxiv,kaggle,huggingface,google_trends}.jsonl
Output: data/processed/<snapshot_id>/posts.parquet       (this snapshot only)
        data/processed/<snapshot_id>/rejected.parquet    (dropped rows + reason, for auditing)
        data/processed/<snapshot_id>/google_trends.parquet  (keyword x day search interest, not posts)
        data/warehouse/posts.parquet                     (incremental time-indexed store, all snapshots)

Steps: normalize schema -> validate -> clean text -> filter (length, language)
       -> exact + near-duplicate removal -> hash author ids -> extract arXiv / GitHub links
       -> merge into warehouse (dedup on post_id, keep latest engagement numbers)
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
from pathlib import Path

import pandas as pd
from rp_common import (
    DATA_ROOT,
    Manifest,
    get_logger,
    load_config,
    resolve_snapshot,
    set_latest,
    stage_dir,
    write_manifest,
)

from preprocessing.sources import (
    normalize_arxiv,
    normalize_google_trends,
    normalize_huggingface,
    normalize_kaggle,
)

log = get_logger("preprocessing")

SCHEMA = [
    "post_id", "platform", "kind", "community", "author_hash", "created_at", "text",
    "title", "score", "num_comments", "day_rank", "points_pct", "sample_weight", "url", "arxiv_ids", "github_urls", "synthetic",
    "synthetic_topic", "snapshot_id",
]
URL_RE = re.compile(r"https?://\S+")
ARXIV_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})")
GITHUB_RE = re.compile(r"https?://github\.com/[\w.-]+/[\w.-]+")
WS_RE = re.compile(r"\s+")


# --------------------------------------------------------------------------- normalize
def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def normalize_hn(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=SCHEMA)
    is_post = df["kind"] == "post"
    return pd.DataFrame({
        "post_id": "hn:" + df["id"].astype(str),
        "platform": "hn",
        "kind": df["kind"],
        "community": "hackernews",
        "author_raw": df["author"],
        "created_at": pd.to_datetime(df["created_utc"], unit="s", utc=True),
        "title": df["title"].where(is_post, ""),
        # stories: title + optional text + linked url (often an arXiv/GitHub link); comments: comment body
        "text": (df["title"].where(is_post, "") + "\n" + df["text"].fillna("").map(_strip_html) + " "
                 + df["url"].where(is_post, "").fillna("")).str.strip(),
        "score": pd.to_numeric(df["points"], errors="coerce").fillna(0).astype(int),
        "num_comments": pd.to_numeric(df["num_comments"], errors="coerce").fillna(0).astype(int),
        # HN rank signal: rank by points among that day's collected stories (comments: parent's rank)
        "day_rank": pd.to_numeric(df["day_rank"], errors="coerce") if "day_rank" in df else None,
        # day-relative popularity percentile and the stratified-sampling weight (1 / sampling rate)
        "points_pct": pd.to_numeric(df["points_pct"], errors="coerce") if "points_pct" in df else None,
        "sample_weight": pd.to_numeric(df["sample_weight"], errors="coerce").fillna(1.0) if "sample_weight" in df else 1.0,
        "url": df["permalink"],
        "synthetic": df["synthetic"].fillna(False).astype(bool) if "synthetic" in df else False,
        # ground-truth topic exists only in the synthetic sample (used to score clustering)
        "synthetic_topic": df["_true_topic"] if "_true_topic" in df else None,
    })


def _strip_html(t: str) -> str:
    t = re.sub(r"<a [^>]*href=\"([^\"]+)\"[^>]*>.*?</a>", r" \1 ", t or "")
    return re.sub(r"<[^>]+>", " ", t)


# --------------------------------------------------------------------------- clean / filter
def clean_text(t: str) -> str:
    t = html.unescape(t or "")
    t = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 \2", t)  # markdown links -> text + url
    t = re.sub(r"[*_`>#]{1,3}", " ", t)
    return WS_RE.sub(" ", t).strip()


def is_english(t: str) -> bool:
    try:
        from langdetect import DetectorFactory, detect

        DetectorFactory.seed = 0
        return detect(URL_RE.sub(" ", t)) == "en"
    except Exception:
        # langdetect fails on very short / symbol-only strings -> fall back to ASCII ratio
        return sum(c.isascii() for c in t) / max(len(t), 1) > 0.9


def shingles(t: str, k: int = 5) -> set[str]:
    w = re.findall(r"\w+", URL_RE.sub(" ", t.lower()))
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def near_duplicates(texts: list[str], threshold: float) -> set[int]:
    """Indices to drop: posts whose 5-shingle Jaccard with an earlier post >= threshold.

    Uses MinHash-free bucketing by first 8 words to stay O(n) for our data sizes.
    """
    drop, buckets = set(), {}
    sh = [shingles(t) for t in texts]
    for i, t in enumerate(texts):
        key = " ".join(re.findall(r"\w+", t.lower())[:8])
        for j in buckets.get(key, []):
            inter = len(sh[i] & sh[j])
            if inter and inter / len(sh[i] | sh[j]) >= threshold:
                drop.add(i)
                break
        else:
            buckets.setdefault(key, []).append(i)
    return drop


def hash_author(a, salt: str) -> str | None:
    if a is None or (isinstance(a, float) and pd.isna(a)) or str(a) in {"None", "[deleted]"}:
        return None
    return hashlib.sha256(f"{salt}:{a}".encode()).hexdigest()[:16]


def validate(df: pd.DataFrame) -> pd.Series:
    """Row-level validation. Returns a reason string per row ('' = valid)."""
    reason = pd.Series("", index=df.index)
    reason[df["post_id"].isna()] = "missing_id"
    reason[df["created_at"].isna()] = "bad_timestamp"
    future = df["created_at"] > pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=1)
    reason[future] = "future_timestamp"
    return reason


# --------------------------------------------------------------------------- main
def main() -> None:
    cfg = load_config()["preprocessing"]
    snapshot_id = resolve_snapshot("raw")
    raw_dir = DATA_ROOT / "raw" / snapshot_id
    out_dir = stage_dir("processed", snapshot_id)
    salt = os.environ.get(cfg["author_hash_salt_env"], "researchpulse-dev-salt")
    log.info("snapshot_id=%s reading %s", snapshot_id, raw_dir)

    frames = [
        # hn.jsonl = file name used by snapshots taken before the source switch
        normalize_hn(read_jsonl(raw_dir / "hackernews.jsonl") + read_jsonl(raw_dir / "hn.jsonl")),
        normalize_arxiv(read_jsonl(raw_dir / "arxiv.jsonl")),
        normalize_kaggle(read_jsonl(raw_dir / "kaggle.jsonl")),
        normalize_huggingface(read_jsonl(raw_dir / "huggingface.jsonl")),
    ]
    frames = [f for f in frames if not f.empty]
    if not frames:
        # e.g. a nightly run where no source had anything new: keep the warehouse, record an empty snapshot
        log.info("raw snapshot %s has no new rows -> warehouse unchanged", snapshot_id)
        pd.DataFrame(columns=SCHEMA).to_parquet(out_dir / "posts.parquet", index=False)
        m = Manifest(snapshot_id=snapshot_id, stage="processed", params=cfg)
        m.add_parent("raw", snapshot_id)
        m.add_file(out_dir / "posts.parquet", rows=0)
        m.metrics = {"rows_in": 0, "rows_out": 0}
        write_manifest(m)
        set_latest("processed", snapshot_id)
        return
    df = pd.concat(frames, ignore_index=True)
    n_in = len(df)
    log.info("loaded %d raw rows (%s)", n_in, df["platform"].value_counts().to_dict())

    rejected = []

    def reject(mask: pd.Series, why: str) -> None:
        nonlocal df
        if mask.any():
            r = df[mask].copy()
            r["reject_reason"] = why
            rejected.append(r)
            log.info("drop %-22s %5d rows", why, int(mask.sum()))
        df = df[~mask].copy()

    reasons = validate(df)
    for why in [r for r in reasons.unique() if r]:
        reject(reasons == why, why)

    df["text"] = df["text"].map(clean_text)
    df["title"] = df["title"].map(clean_text)
    reject(df["text"].str.len() < cfg["min_chars"], "too_short")
    df["text"] = df["text"].str.slice(0, cfg["max_chars"])
    if cfg["english_only"]:
        reject(~df["text"].map(is_english), "non_english")

    reject(df.duplicated("post_id", keep="first"), "duplicate_id")
    reject(df.duplicated("text", keep="first"), "exact_duplicate_text")
    df = df.sort_values("created_at").reset_index(drop=True)
    nd = near_duplicates(df["text"].tolist(), cfg["near_duplicate_threshold"])
    reject(df.index.isin(nd), "near_duplicate_text")

    df["author_hash"] = df["author_raw"].map(lambda a: hash_author(a, salt))
    df["arxiv_ids"] = df["text"].map(lambda t: sorted(set(ARXIV_RE.findall(t))))
    df["github_urls"] = df["text"].map(lambda t: sorted(set(GITHUB_RE.findall(t))))
    df["snapshot_id"] = snapshot_id
    df["synthetic"] = df["synthetic"].fillna(False).astype(bool)
    df = df.reindex(columns=SCHEMA)  # sources without a column (e.g. day_rank) get NaN

    posts_path = out_dir / "posts.parquet"
    df.to_parquet(posts_path, index=False)
    rej = pd.concat(rejected, ignore_index=True) if rejected else pd.DataFrame(columns=SCHEMA + ["reject_reason"])
    rej = rej.drop(columns=["author_raw"], errors="ignore")  # never persist raw usernames
    rej_path = out_dir / "rejected.parquet"
    rej[["post_id", "platform", "text", "reject_reason"]].to_parquet(rej_path, index=False)

    # ---- incremental warehouse: accumulate every snapshot for time-series analysis
    wh_dir = DATA_ROOT / "warehouse"
    wh_dir.mkdir(parents=True, exist_ok=True)
    wh_path = wh_dir / "posts.parquet"
    if wh_path.exists() and os.environ.get("RESET_WAREHOUSE") != "1":
        wh = pd.concat([pd.read_parquet(wh_path), df], ignore_index=True)
        wh = wh.drop_duplicates("post_id", keep="last")  # newest engagement counts win
    else:
        wh = df
    # never mix synthetic sample data with real API data in one warehouse
    if (~df["synthetic"]).any():
        wh = wh[~wh["synthetic"]]
    wh = wh.sort_values("created_at").reset_index(drop=True)
    wh.to_parquet(wh_path, index=False)
    log.info("warehouse now %d posts spanning %s .. %s", len(wh), wh["created_at"].min(), wh["created_at"].max())

    m = Manifest(snapshot_id=snapshot_id, stage="processed", params=cfg)
    m.add_parent("raw", snapshot_id)
    m.add_file(posts_path, rows=len(df))
    m.add_file(rej_path, rows=len(rej))

    # ---- Google Trends: keyword x day time series, kept separate from the documents
    gt = normalize_google_trends(read_jsonl(raw_dir / "google_trends.jsonl"))
    if len(gt):
        gt_path = out_dir / "google_trends.parquet"
        gt.to_parquet(gt_path, index=False)
        m.add_file(gt_path, rows=len(gt))
        log.info("google trends: %d keyword-days for %d keywords", len(gt), gt["keyword"].nunique())
    m.metrics = {
        "rows_in": n_in,
        "rows_out": len(df),
        "rows_rejected": len(rej),
        "reject_reasons": rej["reject_reason"].value_counts().to_dict() if len(rej) else {},
        "by_platform": df["platform"].value_counts().to_dict(),
        "warehouse_rows": len(wh),
        "date_range": [str(df["created_at"].min()), str(df["created_at"].max())],
    }
    write_manifest(m)
    set_latest("processed", snapshot_id)
    log.info("done. %d -> %d rows. metrics=%s", n_in, len(df), json.dumps(m.metrics, default=str))


if __name__ == "__main__":
    main()
