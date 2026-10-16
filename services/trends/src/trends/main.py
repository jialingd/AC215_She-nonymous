"""Trends container (baseline trend model): topics over time -> ranked emerging topics.

Input : data/warehouse/posts.parquet + data/topics/<snapshot_id>/doc_topics.parquet
Output: data/trends/<snapshot_id>/
          topic_daily.parquet   topic x day: posts, engagement, unique authors, communities, platforms
          trends.json           ranked topics at the latest date with features, scores, sparkline
          backtest.json         precision@K of each scorer over historical as-of dates
          manifest.json

Scorers compared (proposal "Success and Evaluation"):
  popularity      current 7-day volume                      (baseline 1)
  wow_growth      week-over-week volume growth              (baseline 2)
  ma_zscore       z-score of last-7-day mean vs prior window (baseline 3)
  rule_score      our rule-based emerging score (growth + acceleration + author growth + engagement growth
                  + community diversity + cross-platform, penalised if already large)
  logreg          logistic regression on the same features, trained on earlier as-of dates

Backtest label for topic k at as-of date t: volume in (t, t+7d] >= growth_label_ratio x volume in
(t-7d, t] and at least min_topic_posts posts. Precision@K = share of top-K topics that grew.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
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

log = get_logger("trends")
MODEL_VERSION = "trends-baseline-v0.3"
FEATURES = ["log_volume", "log_growth", "acceleration", "ma_zscore", "author_growth",
            "n_communities", "cross_platform", "share", "log_engagement", "engagement_growth"]


# platform values written by preprocessing (keep in sync with preprocessing/sources.py)
PLATFORMS = ("hn", "arxiv", "kaggle", "hf")


def daily_table(posts: pd.DataFrame) -> pd.DataFrame:
    posts = posts[posts["topic_id"] != -1].copy()
    posts["day"] = posts["created_at"].dt.tz_convert("UTC").dt.floor("D")
    posts["engagement"] = posts["score"] + posts["num_comments"]
    g = posts.groupby(["topic_id", "day"])
    daily = g.agg(
        posts=("post_id", "count"),
        engagement=("engagement", "sum"),
        points=("score", "sum"),  # HN points (other sources: likes / votes once their collectors exist)
        comments=("num_comments", "sum"),
        unique_authors=("author_hash", "nunique"),
        communities=("community", "nunique"),
        # one count column per source (hn, arxiv, kaggle, hf), used by the cross-platform feature and the app
        **{p: ("platform", (lambda s, p=p: int((s == p).sum()))) for p in PLATFORMS},
    ).reset_index()
    # fill missing days with zeros so windows are calendar-aligned
    days = pd.date_range(daily["day"].min(), daily["day"].max(), freq="D", tz="UTC")
    idx = pd.MultiIndex.from_product([daily["topic_id"].unique(), days], names=["topic_id", "day"])
    return daily.set_index(["topic_id", "day"]).reindex(idx, fill_value=0).reset_index()


def features_at(daily: pd.DataFrame, posts: pd.DataFrame, t: pd.Timestamp, sw: int, lw: int) -> pd.DataFrame:
    """Features for every topic using only data with day <= t."""
    recent = daily[(daily["day"] > t - pd.Timedelta(days=sw)) & (daily["day"] <= t)]
    prev = daily[(daily["day"] > t - pd.Timedelta(days=2 * sw)) & (daily["day"] <= t - pd.Timedelta(days=sw))]
    base = daily[(daily["day"] > t - pd.Timedelta(days=sw + lw)) & (daily["day"] <= t - pd.Timedelta(days=sw))]
    half = sw // 2 or 1
    last_half = daily[(daily["day"] > t - pd.Timedelta(days=half)) & (daily["day"] <= t)]
    first_half = daily[(daily["day"] > t - pd.Timedelta(days=2 * half)) & (daily["day"] <= t - pd.Timedelta(days=half))]

    p = posts[(posts["created_at"] > t - pd.Timedelta(days=sw)) & (posts["created_at"] <= t + pd.Timedelta(days=1))]
    pp = posts[(posts["created_at"] > t - pd.Timedelta(days=2 * sw)) & (posts["created_at"] <= t - pd.Timedelta(days=sw) + pd.Timedelta(days=1))]

    f = pd.DataFrame(index=pd.Index(sorted(daily["topic_id"].unique()), name="topic_id"))
    f["volume"] = recent.groupby("topic_id")["posts"].sum()
    f["prev_volume"] = prev.groupby("topic_id")["posts"].sum()
    f["base_mean"] = base.groupby("topic_id")["posts"].mean()
    f["base_std"] = base.groupby("topic_id")["posts"].std()
    f["recent_mean"] = recent.groupby("topic_id")["posts"].mean()
    f["engagement"] = recent.groupby("topic_id")["engagement"].sum()  # points + comments
    f["prev_engagement"] = prev.groupby("topic_id")["engagement"].sum()
    f["authors"] = p.groupby("topic_id")["author_hash"].nunique()
    f["prev_authors"] = pp.groupby("topic_id")["author_hash"].nunique()
    f["n_communities"] = p.groupby("topic_id")["community"].nunique()
    f["cross_platform"] = (p.groupby("topic_id")["platform"].nunique() > 1).astype(float)
    f["v_last_half"] = last_half.groupby("topic_id")["posts"].sum()
    f["v_first_half"] = first_half.groupby("topic_id")["posts"].sum()
    f = f.fillna(0)

    f["log_volume"] = np.log1p(f["volume"])
    f["log_growth"] = np.log((f["volume"] + 1) / (f["prev_volume"] + 1))
    f["acceleration"] = np.log((f["v_last_half"] + 1) / (f["v_first_half"] + 1))
    f["ma_zscore"] = (f["recent_mean"] - f["base_mean"]) / (f["base_std"].replace(0, np.nan).fillna(1.0))
    f["author_growth"] = np.log((f["authors"] + 1) / (f["prev_authors"] + 1))
    f["share"] = f["volume"] / max(f["volume"].sum(), 1)
    f["log_engagement"] = np.log1p(f["engagement"])
    f["engagement_growth"] = np.log((f["engagement"] + 1) / (f["prev_engagement"] + 1))
    return f


def rule_score(f: pd.DataFrame) -> pd.Series:
    """Emerging = growing fast, accelerating, broadening, but not already one of the largest topics."""
    z = lambda s: (s - s.mean()) / (s.std() or 1.0)  # noqa: E731
    large = (f["share"] > f["share"].quantile(0.8)).astype(float)
    return (
        1.0 * z(f["log_growth"]) + 0.5 * z(f["acceleration"]) + 0.7 * z(f["author_growth"])
        + 0.4 * z(f["engagement_growth"]) + 0.3 * z(f["n_communities"]) + 0.3 * f["cross_platform"]
        - 0.5 * large
    )


def future_label(daily: pd.DataFrame, t: pd.Timestamp, sw: int, ratio: float, min_posts: int) -> pd.Series:
    cur = daily[(daily["day"] > t - pd.Timedelta(days=sw)) & (daily["day"] <= t)].groupby("topic_id")["posts"].sum()
    nxt = daily[(daily["day"] > t) & (daily["day"] <= t + pd.Timedelta(days=sw))].groupby("topic_id")["posts"].sum()
    cur, nxt = cur.align(nxt, fill_value=0)
    return ((nxt >= ratio * cur.clip(lower=1)) & (nxt >= min_posts)).astype(int)


def precision_at_k(score: pd.Series, label: pd.Series, k: int) -> float:
    top = score.sort_values(ascending=False).head(k).index
    return float(label.reindex(top).fillna(0).mean())


def backtest(daily, posts, cfg) -> tuple[dict, object | None]:
    sw, lw, k = cfg["short_window"], cfg["long_window"], cfg["top_k"]
    first, last = daily["day"].min(), daily["day"].max()
    dates = pd.date_range(first + pd.Timedelta(days=sw + lw), last - pd.Timedelta(days=sw), freq="D", tz="UTC")
    if len(dates) < 4:
        log.warning("only %d backtest dates (need >= 4); collect more days of data first", len(dates))
        return {"n_asof_dates": len(dates), "note": "not enough history for backtest"}, None

    rows = []
    for t in dates:
        f = features_at(daily, posts, t, sw, lw)
        f["label"] = future_label(daily, t, sw, cfg["growth_label_ratio"], cfg["min_topic_posts"])
        f["rule_score"] = rule_score(f)
        f["asof"] = t
        rows.append(f.reset_index())
    bt = pd.concat(rows, ignore_index=True).fillna(0)

    # time-ordered split: first 60% of as-of dates train the logistic regression, rest evaluate everything
    split = dates[int(len(dates) * 0.6)]
    train, test = bt[bt["asof"] < split], bt[bt["asof"] >= split]
    model = None
    if train["label"].nunique() == 2:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        model.fit(train[FEATURES], train["label"])
        test = test.assign(logreg=model.predict_proba(test[FEATURES])[:, 1])

    scorers = {"popularity": "volume", "engagement": "log_engagement", "wow_growth": "log_growth",
               "ma_zscore": "ma_zscore", "rule_score": "rule_score"}
    if model is not None:
        scorers["logreg"] = "logreg"
    res = {}
    for name, col in scorers.items():
        ps = [precision_at_k(g.set_index("topic_id")[col], g.set_index("topic_id")["label"], k)
              for _, g in test.groupby("asof")]
        res[name] = round(float(np.mean(ps)), 4)
    out = {
        "n_asof_dates": len(dates),
        "train_dates": [str(dates[0].date()), str((split - pd.Timedelta(days=1)).date())],
        "test_dates": [str(split.date()), str(dates[-1].date())],
        "positive_rate_test": round(float(test["label"].mean()), 4),
        f"precision_at_{k}": res,
    }
    if model is not None:
        coefs = model[-1].coef_[0]
        out["logreg_coefficients"] = {f: round(float(c), 3) for f, c in zip(FEATURES, coefs)}
    return out, model


def main() -> None:
    cfg = load_config()["trends"]
    snapshot_id = resolve_snapshot("topics")
    out_dir = stage_dir("trends", snapshot_id)
    posts = pd.read_parquet(DATA_ROOT / "warehouse" / "posts.parquet")
    dt = pd.read_parquet(DATA_ROOT / "topics" / snapshot_id / "doc_topics.parquet")
    topics = {t["topic_id"]: t for t in json.loads((DATA_ROOT / "topics" / snapshot_id / "topics.json").read_text())}
    posts = posts.merge(dt, on="post_id", how="inner")
    log.info("snapshot_id=%s %d posts, %d topics", snapshot_id, len(posts), len(topics))

    daily = daily_table(posts)
    daily.to_parquet(out_dir / "topic_daily.parquet", index=False)

    bt, model = backtest(daily, posts, cfg)
    (out_dir / "backtest.json").write_text(json.dumps(bt, indent=2))
    log.info("backtest: %s", json.dumps(bt))

    # ---- rank topics as of the latest day
    t = daily["day"].max()
    f = features_at(daily, posts, t, cfg["short_window"], cfg["long_window"])
    f["rule_score"] = rule_score(f)
    f["confidence"] = model.predict_proba(f[FEATURES])[:, 1] if model is not None else np.nan
    f = f[f["volume"] >= cfg["min_topic_posts"]].sort_values("rule_score", ascending=False)

    spark_days = pd.date_range(t - pd.Timedelta(days=27), t, freq="D", tz="UTC")
    ranked = []
    for rank, (tid, r) in enumerate(f.iterrows(), start=1):
        s = daily[daily["topic_id"] == tid].set_index("day")["posts"].reindex(spark_days, fill_value=0)
        meta = topics.get(tid, {})
        ranked.append({
            "rank": rank,
            "topic_id": int(tid),
            "label": meta.get("label"),
            "keywords": meta.get("keywords", [])[:8],
            "trend_score": round(float(r["rule_score"]), 3),
            "confidence": None if np.isnan(r["confidence"]) else round(float(r["confidence"]), 3),
            "volume_7d": int(r["volume"]),
            "growth_wow": round(float(np.expm1(r["log_growth"])), 3),
            "unique_authors_7d": int(r["authors"]),
            "engagement_7d": int(r["engagement"]),
            "engagement_growth_wow": round(float(np.expm1(r["engagement_growth"])), 3),
            "communities_7d": int(r["n_communities"]),
            "cross_platform": bool(r["cross_platform"]),
            "sparkline_28d": s.astype(int).tolist(),
            "representative_post_ids": meta.get("representative_post_ids", []),
            "arxiv_ids": meta.get("arxiv_ids", {}),
        })
    payload = {"asof": str(t.date()), "snapshot_id": snapshot_id, "model_version": MODEL_VERSION,
               "synthetic_data": bool(posts["synthetic"].any()),
               "platforms": posts["platform"].value_counts().to_dict(), "topics": ranked}
    (out_dir / "trends.json").write_text(json.dumps(payload, indent=2))

    exp_dir = DATA_ROOT / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "trends.jsonl", "a") as fh:
        fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "snapshot_id": snapshot_id,
                             "model_version": MODEL_VERSION, "params": cfg, "backtest": bt}) + "\n")

    m = Manifest(snapshot_id=snapshot_id, stage="trends", params={**cfg, "model_version": MODEL_VERSION})
    m.add_parent("topics", snapshot_id)
    m.add_file(out_dir / "topic_daily.parquet", rows=len(daily))
    m.add_file(out_dir / "trends.json", rows=len(ranked))
    m.add_file(out_dir / "backtest.json")
    m.metrics = {"asof": str(t.date()), "n_ranked_topics": len(ranked), "backtest": bt}
    write_manifest(m)
    set_latest("trends", snapshot_id)
    for r in ranked[:5]:
        log.info("#%d %-45s score=%6.2f vol7d=%3d wow=%+.0f%% authors=%d xplat=%s", r["rank"], r["label"][:45],
                 r["trend_score"], r["volume_7d"], 100 * r["growth_wow"], r["unique_authors_7d"], r["cross_platform"])


if __name__ == "__main__":
    main()
