"""Preprocessing container: raw snapshot -> clean, unified, deduplicated posts table.

Input : data/raw/<snapshot_id>/{hackernews,arxiv,huggingface,hf_articles}.jsonl
Output: data/processed/<snapshot_id>/posts.parquet       (this snapshot only)
        data/processed/<snapshot_id>/rejected.parquet    (dropped rows + reason, for auditing)
        data/warehouse/posts.parquet                     (incremental time-indexed store, all snapshots)

Steps: normalize schema -> validate -> clean text -> filter (length, language)
       -> exact + near-duplicate removal -> hash author ids -> extract arXiv / GitHub links
       -> merge into warehouse (dedup on post_id, keep latest engagement numbers)
       -> apply the HN engagement refresh (hackernews_engagement.jsonl: points / comments of days that turned 30
          days old) to stories already in the warehouse
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import re
from pathlib import Path

import pandas as pd
from rp_common import remote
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
    normalize_hf_articles,
    normalize_huggingface,
)

log = get_logger("preprocessing")

SCHEMA = [
    "post_id", "platform", "kind", "community", "author_hash", "created_at", "text",
    "title", "score", "num_comments", "day_rank", "points_pct", "sample_weight", "url", "arxiv_ids", "github_urls",
    "snapshot_id",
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


# Prefixing ids with the platform ("hn:", "arxiv:", "hf:") keeps post_id unique across sources in the warehouse.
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
        # Raw username is kept only in memory until hash_author(); it is never written to processed/warehouse files.
        "author_raw": df["author"],
        "created_at": pd.to_datetime(df["created_utc"], unit="s", utc=True),
        "title": df["title"].where(is_post, ""),
        # stories only (no comment texts are collected): title + Ask/Show HN text + linked url
        "text": (df["title"].where(is_post, "") + "\n" + df["text"].fillna("").map(_strip_html) + " "
                 + df["url"].where(is_post, "").fillna("")).str.strip(),
        "score": pd.to_numeric(df["points"], errors="coerce").fillna(0).astype(int),
        "num_comments": pd.to_numeric(df["num_comments"], errors="coerce").fillna(0).astype(int),
        # HN rank signal: rank by points among that day's collected AI/ML stories
        "day_rank": pd.to_numeric(df["day_rank"], errors="coerce") if "day_rank" in df else None,
        # day-relative popularity percentile and the stratified-sampling weight (1 / sampling rate)
        "points_pct": pd.to_numeric(df["points_pct"], errors="coerce") if "points_pct" in df else None,
        "sample_weight": pd.to_numeric(df["sample_weight"], errors="coerce").fillna(1.0) if "sample_weight" in df else 1.0,
        "url": df["permalink"],
    })


def normalize_hn_engagement(rows: list[dict]) -> pd.DataFrame:
    """hackernews_engagement.jsonl (the collector's T-30 refresh) -> post_id, score, num_comments."""
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=["post_id", "score", "num_comments"])
    return pd.DataFrame({
        "post_id": "hn:" + df["id"].astype(str),
        "score": pd.to_numeric(df["points"], errors="coerce").fillna(0).astype(int),
        "num_comments": pd.to_numeric(df["num_comments"], errors="coerce").fillna(0).astype(int),
    })


def apply_engagement_updates(wh: pd.DataFrame, upd: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Overwrite score / num_comments of warehouse rows with the refreshed values. Returns (warehouse, rows updated).

    Only rows that are already in the warehouse change: a refreshed story that was not kept at T-7 (low-tier sample,
    AI/ML filter, text filters) is ignored, so the refresh never adds a post and every count stays as collected.
    """
    if upd.empty or wh.empty:
        return wh, 0
    new = upd.drop_duplicates("post_id", keep="last").set_index("post_id")
    hit = wh["post_id"].isin(new.index)
    if not hit.any():
        return wh, 0
    wh = wh.copy()
    ids = wh.loc[hit, "post_id"]
    wh.loc[hit, "score"] = ids.map(new["score"]).to_numpy()
    wh.loc[hit, "num_comments"] = ids.map(new["num_comments"]).to_numpy()
    return wh, int(hit.sum())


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

        # langdetect is randomised by default; a fixed seed makes the language filter deterministic across re-runs.
        DetectorFactory.seed = 0
        return detect(URL_RE.sub(" ", t)) == "en"
    except Exception:
        # langdetect fails on very short / symbol-only strings -> fall back to ASCII ratio
        return sum(c.isascii() for c in t) / max(len(t), 1) > 0.9


def shingles(t: str, k: int = 5) -> set[str]:
    # Lower-cased words with URLs removed, so posts differing only in a link or tracking parameter still match.
    w = re.findall(r"\w+", URL_RE.sub(" ", t.lower()))
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def near_duplicates(texts: list[str], threshold: float) -> set[int]:
    """Indices to drop: posts whose 5-shingle Jaccard with an earlier post >= threshold.

    Uses MinHash-free bucketing by first 8 words to stay O(n) for our data sizes. Shingles are computed only
    for posts that share a bucket, so memory stays small even for the 200k+ arXiv abstracts of the history.
    """
    drop, buckets, cache = set(), {}, {}

    def sh(i: int) -> set[str]:
        if i not in cache:
            cache[i] = shingles(texts[i])
        return cache[i]

    for i, t in enumerate(texts):
        # Why word 5-gram Jaccard >= 0.92 (configs/pipeline.yaml): 5-word shingles are order-sensitive, so only copies
        # with tiny edits (reposts, punctuation, an appended link/tag) score that high, while different posts about
        # the same topic share few 5-grams and are kept - they are exactly the trend signal we want to count.
        # Trade-off of this bucketing: only posts sharing their first 8 words are compared (avoids O(n^2) over the
        # 200k+ arXiv history), so a near-copy with a reworded opening is not caught.
        key = " ".join(re.findall(r"\w+", t.lower())[:8])
        for j in buckets.get(key, []):
            a, b = sh(i), sh(j)
            inter = len(a & b)
            if inter and inter / len(a | b) >= threshold:
                drop.add(i)
                break
        else:
            buckets.setdefault(key, []).append(i)
    return drop


def hash_author(a, salt: str) -> str | None:
    if a is None or (isinstance(a, float) and pd.isna(a)) or str(a) in {"None", "[deleted]"}:
        return None
    # Why salted: usernames / author names are public, so an unsalted hash could be reversed by hashing a list of known
    # names. A secret salt prevents that while the same author still maps to the same hash across snapshots,
    # which trends needs for its unique-author counts. 16 hex chars = 64 bits, collisions negligible at our size.
    return hashlib.sha256(f"{salt}:{a}".encode()).hexdigest()[:16]


def validate(df: pd.DataFrame) -> pd.Series:
    """Row-level validation. Returns a reason string per row ('' = valid)."""
    reason = pd.Series("", index=df.index)
    reason[df["post_id"].isna()] = "missing_id"
    reason[df["created_at"].isna()] = "bad_timestamp"
    # 1-hour tolerance so small clock differences between an API and this machine are not rejected.
    future = df["created_at"] > pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=1)
    reason[future] = "future_timestamp"
    return reason


# --------------------------------------------------------------------------- main
def main() -> None:
    from rp_common.cli import apply_cli_args

    apply_cli_args()  # --snapshot-id <sid> (Vertex pipeline) = SNAPSHOT_ID=<sid> (docker compose)
    cfg = load_config()["preprocessing"]
    # Bucket hand-off: refresh raw/LATEST from the bucket (skipped when SNAPSHOT_ID is pinned), then resolve the id.
    remote.pull_latest("raw")
    snapshot_id = resolve_snapshot("raw")
    # The warehouse is cumulative across runs, so the current bucket copy must be pulled before appending to it.
    remote.pull(f"raw/{snapshot_id}", "warehouse/posts.parquet")
    raw_dir = DATA_ROOT / "raw" / snapshot_id
    out_dir = stage_dir("processed", snapshot_id)
    # The config only names the env var; the salt value comes from .env (git-ignored), never from code or git.
    # The fallback is a public development value: real runs must set AUTHOR_HASH_SALT, and it must stay the same
    # across runs, otherwise author hashes in the warehouse stop matching.
    # MS3: without .env (Vertex AI) the salt is read from Secret Manager via AUTHOR_HASH_SALT_SECRET; with
    # REQUIRE_SECRETS=1 (set by the pipeline) a missing salt stops the run instead of using the dev value.
    from rp_common.secret_env import load_secret_env

    load_secret_env(cfg["author_hash_salt_env"])
    salt = os.environ.get(cfg["author_hash_salt_env"], "researchpulse-dev-salt")
    log.info("snapshot_id=%s reading %s", snapshot_id, raw_dir)

    frames = [
        # hn.jsonl = file name used by snapshots taken before the source switch
        normalize_hn(read_jsonl(raw_dir / "hackernews.jsonl") + read_jsonl(raw_dir / "hn.jsonl")),
        normalize_arxiv(read_jsonl(raw_dir / "arxiv.jsonl")),
        normalize_huggingface(read_jsonl(raw_dir / "huggingface.jsonl")),
        normalize_hf_articles(read_jsonl(raw_dir / "hf_articles.jsonl")),
    ]
    frames = [f for f in frames if not f.empty]
    # HN engagement refresh (points / comments of days that just turned 30 days old), applied to the warehouse below
    refreshed = normalize_hn_engagement(read_jsonl(raw_dir / "hackernews_engagement.jsonl"))
    wh_path = DATA_ROOT / "warehouse" / "posts.parquet"
    if not frames:
        # e.g. a nightly run where no source had anything new: keep the warehouse, record an empty snapshot
        log.info("raw snapshot %s has no new rows -> no posts added to the warehouse", snapshot_id)
        pd.DataFrame(columns=SCHEMA).to_parquet(out_dir / "posts.parquet", index=False)
        m = Manifest(snapshot_id=snapshot_id, stage="processed", params=cfg)
        m.add_parent("raw", snapshot_id)
        m.add_file(out_dir / "posts.parquet", rows=0)
        m.metrics = {"rows_in": 0, "rows_out": 0}
        to_push = [f"processed/{snapshot_id}", "processed/LATEST"]
        if not refreshed.empty and wh_path.exists():
            wh, n_refreshed = apply_engagement_updates(pd.read_parquet(wh_path), refreshed)
            wh.to_parquet(wh_path, index=False)
            m.metrics["engagement_refreshed"] = n_refreshed
            to_push.insert(1, "warehouse/posts.parquet")
            log.info("engagement refresh: %d of %d stories updated in the warehouse", n_refreshed, len(refreshed))
        write_manifest(m)
        set_latest("processed", snapshot_id)
        # An empty snapshot still gets a manifest and moves LATEST, so the next stages run normally (they re-score
        # the existing warehouse) and the lineage chain raw -> processed has no gap.
        remote.push(*to_push)
        return
    df = pd.concat(frames, ignore_index=True)
    n_in = len(df)
    log.info("loaded %d raw rows (%s)", n_in, df["platform"].value_counts().to_dict())

    rejected = []

    # Why rejected rows are kept with a reason instead of silently dropped: every filtering decision can be
    # audited in rejected.parquet, and the per-reason counts go into the manifest metrics, so the effect of a
    # threshold change (length, language, dedup) is visible run by run.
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

    # Clean first, so the length / language filters and dedup see the text without HTML or markdown noise.
    df["text"] = df["text"].map(clean_text)
    df["title"] = df["title"].map(clean_text)
    reject(df["text"].str.len() < cfg["min_chars"], "too_short")
    # Long texts are truncated, not rejected: a long abstract or Ask HN post is still a valid signal.
    df["text"] = df["text"].str.slice(0, cfg["max_chars"])
    if cfg["english_only"]:
        reject(~df["text"].map(is_english), "non_english")

    reject(df.duplicated("post_id", keep="first"), "duplicate_id")

    # A Hugging Face "daily paper" often *is* a paper already collected independently via arXiv
    # (platform=="arxiv"): same underlying paper, two different post_ids ("arxiv:<id>" vs "hf:paper:<id>"),
    # slightly different text (HF appends ai_keywords tags) -> the exact post_id/text dedup above does not
    # catch it, and topic/trend volume would double-count the paper. Prefer the arXiv row (canonical
    # abstract, no tag noise) and drop the HF duplicate. Only within this snapshot's batch, not against the
    # warehouse -- see TODO.md "Double counting with arXiv" before importing HF history across many snapshots.
    arxiv_ids_present = set(df.loc[df["platform"] == "arxiv", "post_id"].str.slice(len("arxiv:")))
    is_hf_paper = (df["platform"] == "hf") & (df["kind"] == "paper")
    hf_paper_arxiv_id = df["post_id"].where(is_hf_paper).str.slice(len("hf:paper:"))
    reject(is_hf_paper & hf_paper_arxiv_id.isin(arxiv_ids_present), "duplicate_hf_arxiv_paper")

    reject(df.duplicated("text", keep="first"), "exact_duplicate_text")
    # Sort oldest first so near-duplicate removal keeps the original post and drops the later copies.
    df = df.sort_values("created_at").reset_index(drop=True)
    nd = near_duplicates(df["text"].tolist(), cfg["near_duplicate_threshold"])
    reject(df.index.isin(nd), "near_duplicate_text")

    df["author_hash"] = df["author_raw"].map(lambda a: hash_author(a, salt))
    df["arxiv_ids"] = df["text"].map(lambda t: sorted(set(ARXIV_RE.findall(t))))
    df["github_urls"] = df["text"].map(lambda t: sorted(set(GITHUB_RE.findall(t))))
    df["snapshot_id"] = snapshot_id
    df = df.reindex(columns=SCHEMA)  # sources without a column (e.g. day_rank) get NaN

    posts_path = out_dir / "posts.parquet"
    df.to_parquet(posts_path, index=False)
    # Only post_id, platform, text and reason are persisted for rejected rows (no author information).
    rej = pd.concat(rejected, ignore_index=True) if rejected else pd.DataFrame(columns=SCHEMA + ["reject_reason"])
    rej = rej.drop(columns=["author_raw"], errors="ignore")  # never persist raw usernames
    rej_path = out_dir / "rejected.parquet"
    rej[["post_id", "platform", "text", "reject_reason"]].to_parquet(rej_path, index=False)

    # ---- incremental warehouse: accumulate every snapshot for time-series analysis
    wh_path.parent.mkdir(parents=True, exist_ok=True)
    if wh_path.exists() and os.environ.get("RESET_WAREHOUSE") != "1":
        # Dedup across snapshots is by post_id only (text / near-duplicate checks run within this snapshot).
        wh = pd.concat([pd.read_parquet(wh_path), df], ignore_index=True)
        wh = wh.drop_duplicates("post_id", keep="last")  # newest engagement counts win
    else:
        wh = df
    # warehouses written by older versions may still hold rows from the removed offline sample or the
    # removed Kaggle source: drop them, and keep only the current columns
    if "synthetic" in wh:
        wh = wh[~wh["synthetic"].fillna(False).astype(bool)]
    wh = wh[wh["platform"] != "kaggle"].reindex(columns=SCHEMA)
    # after the merge, so the refreshed T-30 numbers win over anything older
    wh, n_refreshed = apply_engagement_updates(wh, refreshed)
    if len(refreshed):
        log.info("engagement refresh: %d of %d stories updated in the warehouse", n_refreshed, len(refreshed))
    wh = wh.sort_values("created_at").reset_index(drop=True)
    # Failure handling: this only rewrites the local cache copy. The bucket warehouse and processed/LATEST change
    # only in the final push below, so a crash before it leaves the shared store at the previous consistent state.
    wh.to_parquet(wh_path, index=False)
    log.info("warehouse now %d posts spanning %s .. %s", len(wh), wh["created_at"].min(), wh["created_at"].max())

    m = Manifest(snapshot_id=snapshot_id, stage="processed", params=cfg)
    m.add_parent("raw", snapshot_id)
    m.add_file(posts_path, rows=len(df))
    m.add_file(rej_path, rows=len(rej))

    m.metrics = {
        "rows_in": n_in,
        "rows_out": len(df),
        "rows_rejected": len(rej),
        "reject_reasons": rej["reject_reason"].value_counts().to_dict() if len(rej) else {},
        "by_platform": df["platform"].value_counts().to_dict(),
        "warehouse_rows": len(wh),
        "engagement_refreshed": n_refreshed,
        "date_range": [str(df["created_at"].min()), str(df["created_at"].max())],
    }
    write_manifest(m)
    set_latest("processed", snapshot_id)
    remote.push(f"processed/{snapshot_id}", "warehouse/posts.parquet", "processed/LATEST")
    log.info("done. %d -> %d rows. metrics=%s", n_in, len(df), json.dumps(m.metrics, default=str))


if __name__ == "__main__":
    main()
