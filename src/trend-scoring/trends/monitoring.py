"""Model monitoring for the trend model: input drift, prediction drift, and realized precision.

Runs at the end of every trends stage (not for TRENDS_EXPERIMENT runs) and writes trends/<sid>/monitoring.json,
which GET /api/meta serves as `model_monitoring`. Three checks:

1. Input drift (train vs serve). PSI of each of the 10 hand-made features between the model's TRAINING period
   (as-of dates in backtest.json train_dates, every `ref_every_days`-th day) and the latest day being ranked.
2. Prediction drift. PSI of the trend scores of this run vs the scores of the previous run
   (monitoring/predictions.jsonl in the bucket).
3. Realized precision@k (online evaluation with delayed labels). Every run stores its top-k topics in
   monitoring/predictions.jsonl. Once `short_window` (7) days of data exist after a stored ranking's as-of date,
   its label is known: did the topic grow >= growth_label_ratio x? The backtest measures this on history; this
   check measures it on rankings the system really served.
   Topic ids are not stable across topic-model runs, so each stored topic keeps a sample of its member post ids
   and is matched to today's topic that holds most of those posts (at least `min_mapped_share`).

PSI (population stability index) = sum((cur% - ref%) * ln(cur% / ref%)) over 10 quantile bins of the reference.
Usual reading: < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 large shift.

Every breached threshold becomes one entry in `alerts` and one WARNING log line starting with
"model monitoring:", which the Cloud Monitoring alert policy (scripts/setup_alerts.sh) matches.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

MONITORING_VERSION = "monitoring-v1"

DEFAULTS = {
    "enabled": True,
    "psi_alert": 0.25,               # PSI above this = large shift -> alert
    "psi_watch": 0.10,               # PSI above this = moderate shift (reported, no alert)
    "psi_bins": 10,
    "ref_every_days": 7,             # reference rows: one training as-of date per week
    "min_realized_precision": 0.30,  # realized precision@k below this -> alert (backtest base rate ~0.2)
    "min_mapped_topics": 3,          # fewer old top-k topics matched today -> no precision verdict
    "min_mapped_share": 0.5,         # share of an old topic's posts that must sit in one current topic
    "member_posts": 300,             # member post ids stored per top-k topic (for the matching)
    "history_keep": 20,              # realized evaluations kept in monitoring.json
}


def settings(cfg: dict | None) -> dict:
    return {**DEFAULTS, **(cfg or {})}


# --------------------------------------------------------------------------- drift
def psi(ref, cur, bins: int = 10, eps: float = 1e-4) -> float | None:
    """Population stability index of `cur` against `ref` (quantile bins of ref). None if either side is empty."""
    ref = np.asarray(ref, dtype=float)
    cur = np.asarray(cur, dtype=float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    if len(ref) < 2 or len(cur) < 1:
        return None
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:  # constant reference: all mass in one bin, compare "equal to it" vs "not"
        same_ref, same_cur = 1.0, float(np.mean(np.isclose(cur, ref[0])))
        p, q = np.array([same_ref, 1 - same_ref]), np.array([same_cur, 1 - same_cur])
    else:
        inner = edges[1:-1]  # values outside the reference range fall into the first / last bin
        p = np.bincount(np.searchsorted(inner, ref, side="right"), minlength=len(edges) - 1) / len(ref)
        q = np.bincount(np.searchsorted(inner, cur, side="right"), minlength=len(edges) - 1) / len(cur)
    p, q = np.clip(p, eps, None), np.clip(q, eps, None)
    return round(float(np.sum((q - p) * np.log(q / p))), 4)


def feature_drift(ref: pd.DataFrame, cur: pd.DataFrame, features: list[str], bins: int = 10) -> dict[str, float | None]:
    return {f: psi(ref[f], cur[f], bins) for f in features}


# --------------------------------------------------------------------------- realized precision
def map_topics(member_posts: dict[int, list[str]], post_topic: dict[str, int], min_share: float) -> dict[int, dict]:
    """Old topic id -> {"topic_id": current topic, "share": share of its sampled posts found there}.

    The current topic is the one holding most of the old topic's sampled posts (outlier topic -1 excluded);
    below `min_share` the topic counts as unmatched (current_topic None)."""
    out = {}
    for old, pids in member_posts.items():
        now = pd.Series([post_topic.get(p) for p in pids], dtype="object").dropna()
        now = now[now != -1]
        if now.empty:
            out[old] = {"topic_id": None, "share": 0.0}
            continue
        top, n = now.value_counts().index[0], int(now.value_counts().iloc[0])
        share = n / len(pids)
        out[old] = {"topic_id": int(top) if share >= min_share else None, "share": round(share, 3)}
    return out


def realized_precision(record: dict, post_topic: dict[str, int], labels: pd.Series, c: dict) -> dict:
    """Evaluate one stored ranking with labels computed on today's data at the ranking's as-of date."""
    members = {int(r["topic_id"]): r.get("member_post_ids", []) for r in record["top"]}
    mapping = map_topics(members, post_topic, c["min_mapped_share"])
    rows = []
    for r in record["top"]:
        m = mapping[int(r["topic_id"])]
        hit = None if m["topic_id"] is None else int(labels.get(m["topic_id"], 0))
        rows.append({"rank": r["rank"], "label": r.get("label"), "old_topic_id": int(r["topic_id"]),
                     "current_topic_id": m["topic_id"], "match_share": m["share"], "grew": hit})
    mapped = [x["grew"] for x in rows if x["grew"] is not None]
    precision = round(float(np.mean(mapped)), 4) if mapped else None
    base_rate = round(float(labels.mean()), 4) if len(labels) else None
    return {"prediction_snapshot_id": record["snapshot_id"], "prediction_asof": record["asof"],
            "ranked_by": record.get("ranked_by"), "k": len(rows), "n_matched": len(mapped),
            "precision_at_k": precision, "base_rate": base_rate,
            "lift": round(precision / base_rate, 2) if precision is not None and base_rate else None,
            "topics": rows}


# --------------------------------------------------------------------------- history files
def _read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            continue  # a truncated line must not break monitoring
    return out


def _append_jsonl(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)


def prediction_record(snapshot_id: str, asof: pd.Timestamp, ranked_by: str, ranked: list[dict],
                      posts: pd.DataFrame, k: int, member_posts: int) -> dict:
    """What a run served: top-k topics with a sample of their (newest) member posts, and all trend scores."""
    top = []
    for r in ranked[:k]:
        sub = posts[posts["topic_id"] == r["topic_id"]].sort_values("created_at", ascending=False)
        top.append({"rank": r["rank"], "topic_id": r["topic_id"], "label": r.get("label"),
                    "trend_score": r.get("trend_score"),
                    "member_post_ids": sub["post_id"].head(member_posts).astype(str).tolist()})
    return {"ts": datetime.now(timezone.utc).isoformat(), "snapshot_id": snapshot_id,
            "asof": str(pd.Timestamp(asof).date()), "ranked_by": ranked_by, "top": top,
            "scores": [r["trend_score"] for r in ranked if r.get("trend_score") is not None]}


# --------------------------------------------------------------------------- the stage step
def run_monitoring(out_dir: Path, history_dir: Path, snapshot_id: str, asof: pd.Timestamp, live: pd.DataFrame,
                   ranked: list[dict], ranked_by: str, posts: pd.DataFrame, backtest: dict, cfg: dict,
                   features: list[str], features_at: Callable[[pd.Timestamp], pd.DataFrame],
                   label_at: Callable[[pd.Timestamp], pd.Series], log, tracker=None,
                   pull: Callable[..., object] = lambda *a: None,
                   push: Callable[..., object] = lambda *a: None) -> dict | None:
    """Compute monitoring.json for this run, update the history files, log one WARNING per alert.

    cfg = the trends config (short_window, top_k, min_topic_posts, monitoring: {...}). `pull` / `push` are
    rp_common.remote.pull / push (no-ops in tests): the history lives in the bucket under monitoring/."""
    c = settings(cfg.get("monitoring"))
    if not c["enabled"]:
        return None
    sw, k, min_posts = cfg["short_window"], cfg["top_k"], cfg["min_topic_posts"]
    pred_file, real_file = history_dir / "predictions.jsonl", history_dir / "realized.jsonl"
    pull("monitoring/predictions.jsonl", "monitoring/realized.jsonl")
    previous = [r for r in _read_jsonl(pred_file) if r.get("snapshot_id") != snapshot_id]
    alerts: list[str] = []

    # 1. input drift: training period vs the latest day (same filter as the ranking: topics with >= min posts)
    feat = {"reference_dates": None, "psi": {}, "max_psi": None, "top_feature": None, "watch": [], "alert": []}
    train = backtest.get("train_dates")
    if train:
        dates = pd.date_range(train[0], train[1], freq=f"{c['ref_every_days']}D", tz="UTC")
        ref = pd.concat([features_at(d) for d in dates], ignore_index=True)
        ref = ref[ref["volume"] >= min_posts]
        feat["reference_dates"] = [str(dates[0].date()), str(dates[-1].date()), len(dates)]
        feat["psi"] = feature_drift(ref, live, features, c["psi_bins"])
        valid = {f: v for f, v in feat["psi"].items() if v is not None}
        if valid:
            feat["top_feature"] = max(valid, key=valid.get)
            feat["max_psi"] = valid[feat["top_feature"]]
            feat["watch"] = sorted(f for f, v in valid.items() if c["psi_watch"] <= v < c["psi_alert"])
            feat["alert"] = sorted(f for f, v in valid.items() if v >= c["psi_alert"])
        for f in feat["alert"]:
            alerts.append(f"input drift: feature {f} PSI {feat['psi'][f]:.2f} > {c['psi_alert']} "
                          f"(training period vs {asof.date()})")

    # 2. prediction drift vs the previous run
    pred = {"previous_snapshot_id": None, "psi": None}
    scores = [r["trend_score"] for r in ranked if r.get("trend_score") is not None]
    prev_same = [r for r in previous if r.get("ranked_by") == ranked_by and r.get("scores")]
    if prev_same and scores:
        pred = {"previous_snapshot_id": prev_same[-1]["snapshot_id"],
                "psi": psi(prev_same[-1]["scores"], scores, c["psi_bins"])}
        if pred["psi"] is not None and pred["psi"] >= c["psi_alert"]:
            alerts.append(f"prediction drift: {ranked_by} score PSI {pred['psi']:.2f} > {c['psi_alert']} "
                          f"vs run {pred['previous_snapshot_id']}")

    # 3. realized precision@k of earlier rankings whose 7-day outcome is now observed
    done = {r["prediction_snapshot_id"] for r in _read_jsonl(real_file)}
    post_topic = dict(zip(posts["post_id"].astype(str), posts["topic_id"].astype(int)))
    new_evals = []
    for rec in previous:
        rec_asof = pd.Timestamp(rec["asof"], tz="UTC")
        if rec["snapshot_id"] in done or rec_asof + pd.Timedelta(days=sw) > asof:
            continue
        ev = realized_precision(rec, post_topic, label_at(rec_asof), c)
        ev["evaluated_at_snapshot_id"], ev["evaluated_asof"] = snapshot_id, str(asof.date())
        new_evals.append(ev)
    history = (_read_jsonl(real_file) + new_evals)[-c["history_keep"]:]
    latest = history[-1] if history else None
    for ev in new_evals:
        if ev["n_matched"] >= c["min_mapped_topics"] and ev["precision_at_k"] < c["min_realized_precision"]:
            alerts.append(f"realized precision@{ev['k']} {ev['precision_at_k']:.2f} < {c['min_realized_precision']} "
                          f"for the ranking of {ev['prediction_asof']} (base rate {ev['base_rate']})")

    out = {
        "version": MONITORING_VERSION, "snapshot_id": snapshot_id, "asof": str(asof.date()), "ranked_by": ranked_by,
        "status": "warning" if alerts else "ok", "alerts": alerts,
        "thresholds": {key: c[key] for key in ("psi_alert", "psi_watch", "min_realized_precision",
                                               "min_mapped_topics")},
        "feature_drift": feat, "prediction_drift": pred,
        "realized": latest and {key: v for key, v in latest.items() if key != "topics"},
        "realized_latest_topics": latest["topics"] if latest else [],
        "realized_history": [{key: h.get(key) for key in ("prediction_asof", "precision_at_k", "base_rate",
                                                          "n_matched")} for h in history],
    }
    (out_dir / "monitoring.json").write_text(json.dumps(out, indent=2))
    _append_jsonl(pred_file, [prediction_record(snapshot_id, asof, ranked_by, ranked, posts, k, c["member_posts"])])
    _append_jsonl(real_file, new_evals)
    push("monitoring/predictions.jsonl", "monitoring/realized.jsonl")

    for a in alerts:
        log.warning("model monitoring: %s", a)
    log.info("model monitoring: status=%s max feature PSI=%s (%s) score PSI=%s realized precision@%d=%s "
             "(%d new evaluation(s))", out["status"], feat["max_psi"], feat["top_feature"], pred["psi"], k,
             latest and latest["precision_at_k"], len(new_evals))
    if tracker is not None:
        tracker.summary({"monitoring/status": out["status"], "monitoring/max_feature_psi": feat["max_psi"],
                         "monitoring/score_psi": pred["psi"],
                         f"monitoring/realized_precision_at_{k}": latest and latest["precision_at_k"]})
        tracker.table("monitoring/feature_psi", [{"feature": f, "psi": v} for f, v in feat["psi"].items()])
    return out
