"""Related topics = semantic similarity + co-movement of the daily series (+ who leads whom).

Written by the trends stage to trends/<snapshot_id>/related.json and served by GET /api/topics/{id}. Replaces
the api's old keyword-overlap list (shared c-TF-IDF keywords), which ignored meaning beyond exact words and
ignored time completely.

Two signals per pair of topics (a, b):

semantic   cosine similarity of the topics' MiniLM centroids (mean of the post embeddings the topic model
           wrote to topics/<sid>/embeddings.npy). Every topic is "AI/ML", so raw cosines are all high; the
           centroids are therefore CENTERED (the mean centroid is subtracted) before the cosine, which keeps
           what is specific to each topic. Range [-1, 1].
correlation Pearson correlation of the topics' activity over the last `window_days` days. The series is the
           change of the log SHARE of all posts (7-day rolling sums): the share removes shocks every topic
           has (arXiv's weekday cycle, overall data growth, a collection gap), the 7-day sums remove the
           weekday cycle that is left, and the day-to-day change removes the slow drift that makes any two
           growing series look correlated. Range [-1, 1].
lead-lag   the same correlation with b shifted by 1..max_lag_days days. When a lagged correlation beats the
           same-day one by `lag_margin`, the pair gets lag_days = L (> 0: a moves first, b follows L days
           later; < 0: b leads).

score = weight_semantic * max(semantic, 0) + weight_correlation * max(best correlation, 0).
A pair is a candidate only if one signal is clearly there (semantic >= min_semantic or correlation >=
min_correlation); each topic keeps its top `k` candidates, each with the reasons that qualified it.

No embeddings (e.g. a tfidf topic model or an old snapshot): semantic falls back to the Jaccard overlap of the
keyword lists, and related.json says so (`semantic_source`).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RELATED_VERSION = "related-v1"

DEFAULTS = {
    "enabled": True,
    "k": 5,
    "window_days": 120,          # history used for the correlation
    "smooth_days": 7,            # rolling sum before the share: removes the weekday cycle
    "max_lag_days": 14,          # lead-lag search range
    "lag_margin": 0.05,          # lagged corr must beat the same-day corr by this much to report a lead
    "min_window_posts": 20,      # topics with fewer posts in the window get no correlation (too noisy)
    "weight_semantic": 0.6,
    "weight_correlation": 0.4,
    "min_semantic": 0.35,        # "similar meaning" reason
    "min_correlation": 0.3,      # "moves together" reason
}


def settings(cfg: dict | None) -> dict:
    return {**DEFAULTS, **(cfg or {})}


# --------------------------------------------------------------------------- semantic
def topic_centroids(embeddings: np.ndarray, topic_ids: np.ndarray, chunk: int = 50_000) -> dict[int, np.ndarray]:
    """Mean embedding per topic (outlier topic -1 left out). `embeddings` may be a read-only memmap: it is read
    in chunks, so 280k x 384 vectors never have to be in memory twice."""
    topic_ids = np.asarray(topic_ids)
    keep = sorted(int(t) for t in np.unique(topic_ids) if t != -1)
    pos = {t: i for i, t in enumerate(keep)}
    sums = np.zeros((len(keep), embeddings.shape[1]), dtype=np.float64)
    counts = np.zeros(len(keep), dtype=np.int64)
    for s in range(0, len(topic_ids), chunk):
        tids = topic_ids[s:s + chunk]
        mask = tids != -1
        if not mask.any():
            continue
        rows = np.asarray(embeddings[s:s + chunk], dtype=np.float64)[mask]
        idx = np.array([pos[int(t)] for t in tids[mask]])
        np.add.at(sums, idx, rows)
        np.add.at(counts, idx, 1)
    return {t: sums[i] / counts[i] for t, i in pos.items() if counts[i] > 0}


def semantic_matrix(centroids: dict[int, np.ndarray], topic_order: list[int]) -> np.ndarray:
    """Centered cosine similarity between topic centroids (NaN for a topic without a centroid)."""
    n = len(topic_order)
    have = [t for t in topic_order if t in centroids]
    out = np.full((n, n), np.nan)
    if len(have) < 2:
        return out
    m = np.vstack([centroids[t] for t in have])
    m = m - m.mean(0)
    m = m / (np.linalg.norm(m, axis=1, keepdims=True) + 1e-12)
    sim = m @ m.T
    idx = [topic_order.index(t) for t in have]
    out[np.ix_(idx, idx)] = sim
    return out


def keyword_matrix(topics: dict[int, dict], topic_order: list[int]) -> np.ndarray:
    """Fallback semantic signal: Jaccard overlap of the c-TF-IDF keyword lists."""
    kws = [set(topics.get(t, {}).get("keywords", [])) for t in topic_order]
    n = len(topic_order)
    out = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            u = len(kws[i] | kws[j])
            out[i, j] = out[j, i] = len(kws[i] & kws[j]) / u if u else 0.0
    np.fill_diagonal(out, 1.0)
    return out


# --------------------------------------------------------------------------- co-movement
def activity_matrix(daily: pd.DataFrame, topic_order: list[int], asof: pd.Timestamp, window_days: int,
                    smooth_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Rows = topics, columns = days of the window: day-to-day change of log(share of 7-day posts).

    Returns (series, window_posts). Days before the window are read too (smooth_days + 1) so the first column
    has a full rolling sum and a previous value."""
    start = asof - pd.Timedelta(days=window_days + smooth_days)
    d = daily[(daily["day"] > start) & (daily["day"] <= asof)]
    wide = (d.pivot_table(index="day", columns="topic_id", values="posts", aggfunc="sum")
              .reindex(columns=topic_order).fillna(0.0).sort_index())
    days = pd.date_range(start + pd.Timedelta(days=1), asof, freq="D", tz=wide.index.tz)
    wide = wide.reindex(days, fill_value=0.0)
    total = daily[(daily["day"] > start) & (daily["day"] <= asof)].groupby("day")["posts"].sum()
    total = total.reindex(days, fill_value=0.0)
    roll = wide.rolling(smooth_days, min_periods=smooth_days).sum()
    roll_total = total.rolling(smooth_days, min_periods=smooth_days).sum()
    share = roll.div(roll_total.replace(0, np.nan), axis=0)
    # +0.5 post in the numerator keeps log finite for days without posts (a smoothed share)
    log_share = np.log((roll + 0.5).div(roll_total.replace(0, np.nan) + 0.5, axis=0)).where(share.notna())
    change = log_share.diff().iloc[-window_days:]
    window_posts = wide.iloc[-window_days:].sum(axis=0).to_numpy()
    return change.T.to_numpy(), window_posts


def _standardize(x: np.ndarray) -> np.ndarray:
    x = np.where(np.isfinite(x), x, np.nan)
    mu = np.nanmean(x, axis=1, keepdims=True)
    sd = np.nanstd(x, axis=1, keepdims=True)
    z = (x - mu) / np.where(sd > 1e-12, sd, np.nan)
    return np.nan_to_num(z)  # NaN (missing day / constant series) contributes 0 to every correlation


def lagged_correlations(x: np.ndarray, max_lag: int) -> np.ndarray:
    """corr[L + max_lag, a, b] = corr(x_a[t], x_b[t + L]) for L in -max_lag..max_lag (L > 0: a leads b)."""
    n, t = x.shape
    out = np.zeros((2 * max_lag + 1, n, n))
    for lag in range(-max_lag, max_lag + 1):
        if t - abs(lag) < 10:
            continue
        a = x[:, :t - lag] if lag >= 0 else x[:, -lag:]
        b = x[:, lag:] if lag >= 0 else x[:, :t + lag]
        out[lag + max_lag] = _standardize(a) @ _standardize(b).T / a.shape[1]
    return out


# --------------------------------------------------------------------------- combine
def build_related(daily: pd.DataFrame, topics: dict[int, dict], asof: pd.Timestamp, cfg: dict | None = None,
                  centroids: dict[int, np.ndarray] | None = None) -> dict:
    """related.json payload: for every topic its top-k related topics with the signals and reasons."""
    c = settings(cfg)
    order = sorted(int(t) for t in set(topics) | set(daily["topic_id"].unique()) if int(t) != -1)
    n = len(order)
    if centroids:
        sem, sem_source = semantic_matrix(centroids, order), "embedding_centroids"
    else:
        sem, sem_source = keyword_matrix(topics, order), "keyword_jaccard"

    x, window_posts = activity_matrix(daily, order, asof, c["window_days"], c["smooth_days"])
    max_lag = int(c["max_lag_days"])
    lagged = lagged_correlations(x, max_lag)
    active = window_posts >= c["min_window_posts"]
    pair_ok = np.outer(active, active)
    same_day = np.where(pair_ok, lagged[max_lag], np.nan)
    best = np.where(pair_ok, lagged.max(0), np.nan)  # strongest positive correlation over all lags
    best_lag = lagged.argmax(0) - max_lag

    out: dict[str, list] = {}
    for i, a in enumerate(order):
        cands = []
        for j, b in enumerate(order):
            if i == j:
                continue
            s = sem[i, j]
            corr0, corr = same_day[i, j], best[i, j]
            lag = int(best_lag[i, j]) if np.isfinite(corr) else 0
            # report a lead only when the shifted series clearly fit better than the same-day one
            lead = lag != 0 and np.isfinite(corr) and corr >= c["min_correlation"] and corr - corr0 >= c["lag_margin"]
            if not lead:
                corr, lag = corr0, 0
            reasons = []
            if np.isfinite(s) and s >= c["min_semantic"]:
                reasons.append("similar_meaning")
            if np.isfinite(corr) and corr >= c["min_correlation"]:
                reasons.append("leads" if lag > 0 else "follows" if lag < 0 else "moves_together")
            if not reasons:
                continue
            score = (c["weight_semantic"] * max(float(np.nan_to_num(s)), 0.0)
                     + c["weight_correlation"] * max(float(np.nan_to_num(corr)), 0.0))
            cands.append({
                "topic_id": b,
                "label": topics.get(b, {}).get("label"),
                "score": round(score, 4),
                "semantic": None if not np.isfinite(s) else round(float(s), 4),
                "correlation": None if not np.isfinite(corr) else round(float(corr), 4),
                "lag_days": lag,
                "reasons": reasons,
            })
        cands.sort(key=lambda r: -r["score"])
        out[str(a)] = cands[: int(c["k"])]

    return {
        "version": RELATED_VERSION,
        "asof": str(pd.Timestamp(asof).date()),
        "semantic_source": sem_source,
        "params": {k: c[k] for k in DEFAULTS if k != "enabled"},
        "n_topics": n,
        "n_active_topics": int(active.sum()),
        "topics": out,
    }


# --------------------------------------------------------------------------- stage output
def write_related_file(out_dir: Path, daily: pd.DataFrame, topics: dict[int, dict], asof: pd.Timestamp,
                       cfg: dict | None, doc_topic_ids: np.ndarray, embeddings_path: Path, log) -> dict | None:
    """Build related.json for the trends snapshot. Returns the payload, or None when disabled.

    embeddings.npy (written by the topic model, row order = doc_topics.parquet) is opened as a memmap. If it is
    missing or its row count does not match doc_topics, the keyword fallback is used and logged."""
    c = settings(cfg)
    if not c["enabled"]:
        return None
    centroids = None
    if embeddings_path.exists():
        emb = np.load(embeddings_path, mmap_mode="r")
        if len(emb) == len(doc_topic_ids):
            centroids = topic_centroids(emb, np.asarray(doc_topic_ids))
        else:
            log.warning("embeddings.npy has %d rows but doc_topics has %d -> related topics use keywords",
                        len(emb), len(doc_topic_ids))
    else:
        log.warning("no %s -> related topics use keyword overlap", embeddings_path.name)
    payload = build_related(daily, topics, asof, c, centroids=centroids)
    (out_dir / "related.json").write_text(json.dumps(payload, indent=2))
    n_links = sum(len(v) for v in payload["topics"].values())
    log.info("related.json: %d topics, %d links (semantic=%s, %d topics active in the %d-day window)",
             payload["n_topics"], n_links, payload["semantic_source"], payload["n_active_topics"],
             c["window_days"])
    return payload
