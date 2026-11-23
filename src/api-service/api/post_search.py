"""Post search over the whole warehouse + weekly mention curve (MS4).

GET /api/posts/search?q=decision+models

/api/search only searches the conference-paper knowledge base, and the dashboard only shows topics the topic
model found (and only the top 50 the LSTM ranks). This endpoint answers the question the other screens cannot:
"how often do people talk about <anything I type>, week by week, over the last three years?" - whether or not
the term became its own topic.

How it works
* The topic_model stage already embeds every warehouse post (MiniLM, cached by post_id) and writes the matrix to
  topics/<sid>/embeddings.npy, row order = doc_topics.parquet. We reuse it: nothing is embedded per request except
  the query (one short string).
* Matching = semantic (cosine >= min_sim) OR lexical (the phrase appears in the text, case-insensitive). MiniLM
  is weak on short keyword queries and exact names (model / method names), so the lexical half catches those.
  `mode` selects one of the two or both (default).
* The curve counts matching posts per week AND their share of all posts that week. The share is the number to
  read: total volume grows over time (Hacker News is collected from 2023-09, arXiv volume rises every year), so
  raw counts rise for almost any query.
* Brute-force search: 280k x 384 dot products (~0.1-0.2 s on Cloud Run's 2 vCPUs), no ANN index needed. Vectors
  are kept as normalized float16 (~215 MB instead of ~430 MB) and scored in float32 chunks (numpy has no fast
  float16 matmul).
* Snapshots without embeddings.npy (the tiny test snapshot, a tfidf run whose vectors do not match the rows)
  still work: lexical only, and the response says so (`semantic_available: false`).

The module imports api.main lazily (inside functions): main.py includes this router at its end, and the tests
replace api.main.DATA_ROOT, which must be read at call time, not at import time.
"""

from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, HTTPException, Query

router = APIRouter()

DEFAULT_MIN_SIM = float(os.environ.get("POST_SEARCH_MIN_SIM", "0.45"))  # calibrate on real queries (README)
SCORE_CHUNK = 50_000  # rows converted float16 -> float32 at a time
META_COLS = ["post_id", "platform", "community", "created_at", "text", "score", "num_comments", "url", "topic_id"]


# --------------------------------------------------------------------------- pure helpers (unit-tested)
def normalize_rows(emb: np.ndarray, chunk: int = SCORE_CHUNK) -> np.ndarray:
    """Unit-length rows as float16, converted chunk by chunk so a memory-mapped float32 file is never copied whole."""
    out = np.empty(emb.shape, dtype=np.float16)
    for i in range(0, len(emb), chunk):
        blk = np.asarray(emb[i:i + chunk], dtype=np.float32)
        out[i:i + chunk] = blk / (np.linalg.norm(blk, axis=1, keepdims=True) + 1e-9)
    return out


def cosine_scores(vecs: np.ndarray, q: np.ndarray, chunk: int = SCORE_CHUNK) -> np.ndarray:
    """Cosine similarity of every (unit-length) row with the query vector."""
    q = np.asarray(q, dtype=np.float32).ravel()
    q = q / (np.linalg.norm(q) + 1e-9)
    out = np.empty(len(vecs), dtype=np.float32)
    for i in range(0, len(vecs), chunk):
        out[i:i + chunk] = np.asarray(vecs[i:i + chunk], dtype=np.float32) @ q
    return out


def lexical_hits(text: pd.Series, q: str) -> np.ndarray:
    """True where the query phrase occurs in the text (case-insensitive; the query is literal, not a regex)."""
    pattern = re.escape(" ".join(q.split()))
    return text.str.contains(pattern, case=False, regex=True, na=False).to_numpy()


def week_start(created_at: pd.Series) -> pd.Series:
    """Monday (00:00, naive UTC) of the week each timestamp falls in."""
    ts = pd.to_datetime(created_at, utc=True).dt.tz_localize(None)
    return ts.dt.to_period("W-SUN").dt.start_time


def weekly_curve(weeks: pd.Series, platforms: pd.Series, hit: np.ndarray, all_weeks: pd.DatetimeIndex,
                 totals: pd.Series, platform_names: tuple[str, ...]) -> list[dict]:
    """One row per week in all_weeks (zeros included, so the line is continuous): matching posts, their split by
    platform, all posts that week, and share = matching / all."""
    h = pd.DataFrame({"week": weeks[hit].to_numpy(), "platform": platforms[hit].to_numpy()})
    by = h.groupby(["week", "platform"]).size().unstack(fill_value=0) if len(h) else pd.DataFrame()
    rows = []
    for wk in all_weeks:
        split = by.loc[wk] if wk in by.index else None
        n = int(split.sum()) if split is not None else 0
        total = int(totals.get(wk, 0))
        rows.append({"week": wk.date().isoformat(), "mentions": n, "total": total,
                     "share": round(n / total, 6) if total else 0.0,
                     **{p: int(split.get(p, 0)) if split is not None else 0 for p in platform_names}})
    return rows


def summarize(curve: list[dict], window: int = 12) -> dict:
    """Headline numbers for the curve: total mentions, peak week, and the mean share of the last `window` weeks
    against the `window` weeks before (None when there is not enough history or no earlier mentions)."""
    shares = [r["share"] for r in curve]
    total = sum(r["mentions"] for r in curve)
    peak = max(curve, key=lambda r: r["mentions"]) if total else None
    recent, prior = shares[-window:], shares[-2 * window:-window]
    ratio = None
    if len(prior) == window and sum(prior) > 0:
        ratio = round((sum(recent) / len(recent)) / (sum(prior) / len(prior)), 3)
    return {"mentions": total, "peak_week": peak["week"] if peak else None,
            "peak_mentions": peak["mentions"] if peak else 0, "recent_vs_prior_share": ratio, "window_weeks": window}


# --------------------------------------------------------------------------- index (one snapshot in memory)
@lru_cache(maxsize=1)
def _index(data_root: str, snapshot_id: str) -> dict:
    """Post metadata in embeddings.npy row order + the normalized vectors (None if unusable) + weekly totals.

    Keyed by (data_root, snapshot_id): the api tests reuse one snapshot id with a different tmp data folder."""
    from api import main as m

    root = Path(data_root)
    tdir = root / "topics" / snapshot_id
    d = m._load(snapshot_id)  # warehouse posts joined with this snapshot's topics (already in memory)
    doc = pd.read_parquet(tdir / "doc_topics.parquet", columns=["post_id"])
    cols = [c for c in META_COLS if c in d["posts"].columns]
    # how="left" keeps doc_topics' row order = embeddings.npy's row order
    meta = doc.merge(d["posts"][cols].drop_duplicates("post_id"), on="post_id", how="left")
    meta = meta.dropna(subset=["created_at"]).reset_index(drop=True) if len(meta) else meta
    keep_rows = doc["post_id"].isin(meta["post_id"]).to_numpy()

    vecs, reason = None, None
    try:
        m.remote.pull(f"topics/{snapshot_id}/embeddings.npy")
    except Exception as e:  # noqa: BLE001 - no embeddings in the bucket: lexical search still works
        m.log.warning("could not pull topics/%s/embeddings.npy (%s) -> lexical post search only", snapshot_id, e)
    path = tdir / "embeddings.npy"
    if not path.exists():
        reason = "no embeddings.npy in this topics snapshot"
    else:
        emb = np.load(path, mmap_mode="r")
        if emb.shape[0] != len(doc):
            reason = f"embeddings.npy has {emb.shape[0]} rows, doc_topics.parquet {len(doc)}"
        else:
            vecs = normalize_rows(emb[keep_rows] if not keep_rows.all() else emb)
    if reason:
        m.log.warning("post search for snapshot %s is lexical only: %s", snapshot_id, reason)

    weeks = week_start(meta["created_at"]) if len(meta) else pd.Series([], dtype="datetime64[ns]")
    totals = weeks.value_counts().sort_index()
    all_weeks = (pd.date_range(weeks.min(), weeks.max(), freq="W-MON") if len(weeks)
                 else pd.DatetimeIndex([]))
    last_day = pd.to_datetime(meta["created_at"], utc=True).max() if len(meta) else None
    m.log.info("post index %s: %d posts, %d weeks, semantic=%s", snapshot_id, len(meta), len(all_weeks),
               vecs is not None)
    return {"meta": meta, "vecs": vecs, "weeks": weeks, "totals": totals, "all_weeks": all_weeks,
            "last_day": last_day, "params": _topic_params(tdir), "lexical_reason": reason}


def _topic_params(tdir: Path) -> dict:
    """embedding backend / model the topic model used (from its manifest), so the query is embedded the same way."""
    try:
        return json.loads((tdir / "manifest.json").read_text()).get("params") or {}
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def _embedder(snapshot_id: str, backend: str, model: str):
    from api import main as m

    emb = m.Embedder(backend, model)
    if emb.backend == "tfidf":  # the fitted TF-IDF + SVD model is part of the snapshot
        m.remote.pull(f"topics/{snapshot_id}/embedder.joblib")
        emb.load(m.DATA_ROOT / "topics" / snapshot_id / "embedder.joblib")
    return emb


def query_vector(idx: dict, snapshot_id: str, q: str) -> np.ndarray:
    """The query embedded like the posts were (same backend and model as the topic model). Tests replace this."""
    from api import main as m

    cfg = m.load_config().get("topic_model", {})
    p = idx["params"]
    backend = p.get("embedding_backend") or cfg.get("embedding_backend", "fastembed")
    model = p.get("embedding_model") or cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    return _embedder(snapshot_id, backend, model).embed([q])[0]


# --------------------------------------------------------------------------- endpoint
@router.get("/api/posts/search")
def search_posts(
    q: str = Query(..., min_length=3, max_length=200, description="any term or phrase, e.g. 'decision models'"),
    mode: str = Query("hybrid", pattern="^(hybrid|semantic|lexical)$"),
    min_sim: float = Query(DEFAULT_MIN_SIM, ge=0.2, le=0.95, description="cosine threshold for a semantic match"),
    k: int = Query(10, ge=1, le=50, description="example posts returned"),
):
    from api import main as m

    sid = m.latest("trends")  # topics/ and trends/ share the snapshot id; _load() is keyed by it
    idx = _index(str(m.DATA_ROOT), sid)
    meta = idx["meta"]
    if not len(meta):
        raise HTTPException(503, "No posts in this snapshot yet - run the pipeline first (just run)")

    semantic_ok = idx["vecs"] is not None
    use_sem = semantic_ok and mode in ("hybrid", "semantic")
    use_lex = mode in ("hybrid", "lexical") or not semantic_ok  # semantic asked but unavailable -> lexical
    sims = cosine_scores(idx["vecs"], query_vector(idx, sid, q)) if use_sem else None
    sem = sims >= min_sim if use_sem else np.zeros(len(meta), dtype=bool)
    lex = lexical_hits(meta["text"], q) if use_lex else np.zeros(len(meta), dtype=bool)
    hit = sem | lex

    curve = weekly_curve(idx["weeks"], meta["platform"], hit, idx["all_weeks"], idx["totals"], m.PLATFORMS)
    last_day = idx["last_day"]
    partial = bool(last_day is not None and len(curve)
                   and (last_day.tz_localize(None).normalize() - pd.Timestamp(curve[-1]["week"])).days < 6)

    # example posts: best semantic matches first, otherwise (lexical only) the most engaged ones
    order = np.flatnonzero(hit)
    if sims is not None:
        order = order[np.argsort(-sims[order], kind="stable")]
    elif "score" in meta.columns:
        order = order[np.argsort(-meta["score"].to_numpy()[order], kind="stable")]
    examples = []
    for i in order[:k]:
        r = meta.iloc[i]
        card = m.post_card(r)
        card.update({"topic_id": int(r.topic_id) if pd.notna(r.get("topic_id")) else None,
                     "similarity": round(float(sims[i]), 4) if sims is not None else None,
                     "match": "both" if sem[i] and lex[i] else "semantic" if sem[i] else "lexical"})
        examples.append(card)

    # where the matches live in the topic model: shows whether the term became (part of) a topic
    topics = m._load(sid)["topics"]
    tc = meta.loc[hit, "topic_id"].value_counts().head(5) if "topic_id" in meta.columns else pd.Series(dtype=int)
    in_topics = [{"topic_id": int(t), "label": topics.get(int(t), {}).get("label", f"topic {t}"), "posts": int(n),
                  "share_of_matches": round(int(n) / int(hit.sum()), 4)} for t, n in tc.items()]

    return {
        "query": q, "mode": mode, "min_sim": min_sim, "snapshot_id": sid,
        "semantic_available": semantic_ok,
        "matches": {"total": int(hit.sum()), "semantic": int(sem.sum()), "lexical": int(lex.sum()),
                    "searched": int(len(meta))},
        "summary": summarize(curve),
        "partial_last_week": partial,
        "weekly": curve,
        "topics": in_topics,
        "posts": examples,
    }
