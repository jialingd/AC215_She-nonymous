"""Trends container: topics over time -> ranked emerging topics.

Input : data/warehouse/posts.parquet + data/topics/<snapshot_id>/doc_topics.parquet
Output: data/trends/<snapshot_id>/
          topic_daily.parquet   topic x day: posts (sample-weighted), engagement, unique authors, communities,
                                platforms
          trends.json           ranked topics at the latest date with features, scores, sparkline
          backtest.json         precision@K of each scorer over historical as-of dates
          hot_model.npz         the hot list's topics (centroids, usual weekly heat): trends/hot_fresh.py scores the
                                nightly fresh feed against them
          hot.json              discussion hot list: what Hacker News + Hugging Face articles talked about in the
                                last 7 days (trends/hot.py; a description, not a forecast; GET /api/hot)
          manifest.json

PRIMARY MODEL: `lstm`, a global sequence model (one LSTM shared by all topics, trends/sequence.py) that reads the
last `lookback` days of each topic's daily series and outputs P(topic grows >= growth_label_ratio x in the next
7 days). trends.json is ranked by this probability. If the LSTM cannot be trained yet (too little history,
or one label class only), the ranking falls back to `rule_score` and trends.json says so (`ranked_by`).

Baselines it is compared with in the backtest (proposal "Success and Evaluation"):
  popularity   current 7-day volume (baseline 1)
  engagement   current 7-day points + comments
  wow_growth   week-over-week volume growth (baseline 2)
  ma_zscore    z-score of last-7-day mean vs prior window (baseline 3)
  rule_score   hand-made emerging score (growth + acceleration + author growth + engagement growth
               + community diversity + cross-platform, penalised if already large)
  logreg       logistic regression on the same hand-made features, trained on earlier as-of dates

Backtest label for topic k at as-of date t: volume in (t, t+7d] >= growth_label_ratio x volume in
(t-7d, t] and at least min_topic_posts posts. Precision@K = share of top-K topics that grew.

HUGGING FACE is an ATTENTION SIGNAL, not volume: a Hugging Face daily paper is (almost always) an arXiv paper
that is already counted via the arxiv source, so counting the hf row too would double the paper. HF rows are
therefore left out of `posts` (volume, label), `engagement`, `unique_authors`, `communities` and the
cross-platform feature (`CORE_PLATFORMS`); they only appear as the per-day `hf` count and `hf_upvotes` columns
of topic_daily.parquet, and the LSTM reads `log1p(hf)` as an input feature.

ENGAGEMENT IS READ ONLY ONCE IT IS FINAL (MS5): ingestion collects every day at T-7 (`window_end_days_ago`), when
all counts are final, and fetches the HN points / comments once more at T-30 (`engagement_refresh_days_ago`). So
the engagement of the last 30 - 7 = 23 days of the data (`engagement_unsettled_days`, derived from the ingestion
config) is still growing. The models never read it: the two engagement features of features_at() use the last
`short_window` days that are final, and the LSTM's engagement input is zero for the last 23 days of every window
(in training, the backtest and the live ranking alike). 0 = the old single collection at T-30.
`TRENDS_COUNT_LAG_DAYS=<L>` simulates a count lag of L days on the same data (the lag 7 / 14 / 30 ablation).

Volumes are SAMPLE-WEIGHTED: the HN collector keeps every high / mid-popularity story but only a random
share of low-popularity ones, each with sample_weight = 1 / sampling rate, so weighted counts estimate the
true number of posts. Sources without a weight count 1 per post.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from rp_common import remote
from rp_common import (
    DATA_ROOT,
    Manifest,
    get_logger,
    load_config,
    resolve_snapshot,
    stage_dir,
    write_manifest,
)
from rp_common.tracking import Tracker

log = get_logger("trends")
# Bumped by hand when features / label / model change; written to trends.json (shown in the app), the manifest
# and experiments/trends.jsonl so every result can be traced to the code version that produced it.
MODEL_VERSION = "trends-lstm-v0.6"  # v0.6: engagement only once final (7-day count lag)
# the 10 hand-made features of the logreg baseline (computed by features_at); the LSTM reads raw daily series instead
FEATURES = ["log_volume", "log_growth", "acceleration", "ma_zscore", "author_growth",
            "n_communities", "cross_platform", "share", "log_engagement", "engagement_growth"]


# platform values written by preprocessing (keep in sync with preprocessing/sources.py)
PLATFORMS = ("hn", "arxiv", "hf")
# platforms that count as topic volume; "hf" is an attention signal only (see module docstring)
CORE_PLATFORMS = ("hn", "arxiv")


def core_posts(posts: pd.DataFrame) -> pd.DataFrame:
    """The posts that count as volume (no Hugging Face rows): input of features_at() / the label."""
    return posts[posts["platform"].isin(CORE_PLATFORMS)]


def daily_table(posts: pd.DataFrame) -> pd.DataFrame:
    posts = posts[posts["topic_id"] != -1].copy()
    posts["day"] = posts["created_at"].dt.tz_convert("UTC").dt.floor("D")
    # sample weight from stratified sampling (HN low-popularity stories); 1 for everything else
    w = pd.to_numeric(posts["sample_weight"], errors="coerce").fillna(1.0) if "sample_weight" in posts else 1.0
    posts["w"] = w
    posts["engagement"] = (posts["score"] + posts["num_comments"]) * posts["w"]
    posts["points_w"] = posts["score"] * posts["w"]
    posts["comments_w"] = posts["num_comments"] * posts["w"]
    core = posts[posts["platform"].isin(CORE_PLATFORMS)]
    daily = core.groupby(["topic_id", "day"]).agg(
        posts=("w", "sum"),
        engagement=("engagement", "sum"),
        points=("points_w", "sum"),  # HN points
        comments=("comments_w", "sum"),
        unique_authors=("author_hash", "nunique"),
        communities=("community", "nunique"),
        # one count column per volume source, used by the cross-platform feature, the LSTM and the app
        **{p: ("platform", (lambda s, p=p: int((s == p).sum()))) for p in CORE_PLATFORMS},
    ).reset_index()
    # Hugging Face: separate columns, never added to posts / engagement / authors / communities. Only days inside
    # the volume sources' range: search hits carry the arXiv date and can be years older, which would stretch
    # the calendar grid (and so the backtest's as-of dates and train / test split) back to them.
    hf_rows = posts[(posts["platform"] == "hf") & posts["day"].between(core["day"].min(), core["day"].max())]
    hf = hf_rows.groupby(["topic_id", "day"]).agg(
        hf=("platform", "size"), hf_upvotes=("score", "sum")).reset_index()
    daily = daily.merge(hf, on=["topic_id", "day"], how="outer")
    daily[["hf", "hf_upvotes"]] = daily[["hf", "hf_upvotes"]].fillna(0).astype(int)
    daily = daily.fillna(0)
    for c in ("unique_authors", "communities", *CORE_PLATFORMS):
        daily[c] = daily[c].astype(int)
    # fill missing days with zeros so windows are calendar-aligned
    days = pd.date_range(daily["day"].min(), daily["day"].max(), freq="D", tz="UTC")
    idx = pd.MultiIndex.from_product([daily["topic_id"].unique(), days], names=["topic_id", "day"])
    return daily.set_index(["topic_id", "day"]).reindex(idx, fill_value=0).reset_index()


def features_at(daily: pd.DataFrame, posts: pd.DataFrame, t: pd.Timestamp, sw: int, lw: int,
                eng_lag: int = 0) -> pd.DataFrame:
    """Features for every topic using only data with day <= t. `posts` must already be core_posts()
    (no Hugging Face rows); `daily` has no hf volume by construction.

    `eng_lag` = days at the end whose engagement is not final yet (engagement_unsettled_days): the engagement
    features then use the last `sw` final days, i.e. windows ending at t - eng_lag. Counts always end at t."""
    recent = daily[(daily["day"] > t - pd.Timedelta(days=sw)) & (daily["day"] <= t)]
    prev = daily[(daily["day"] > t - pd.Timedelta(days=2 * sw)) & (daily["day"] <= t - pd.Timedelta(days=sw))]
    base = daily[(daily["day"] > t - pd.Timedelta(days=sw + lw)) & (daily["day"] <= t - pd.Timedelta(days=sw))]
    half = sw // 2 or 1
    last_half = daily[(daily["day"] > t - pd.Timedelta(days=half)) & (daily["day"] <= t)]
    first_half = daily[(daily["day"] > t - pd.Timedelta(days=2 * half)) & (daily["day"] <= t - pd.Timedelta(days=half))]

    # t is a day at 00:00 UTC while created_at is a timestamp: "+ 1 day" includes all posts of day t itself.
    # Every window ends at t, so no feature uses data after the as-of date.
    p = posts[(posts["created_at"] > t - pd.Timedelta(days=sw)) & (posts["created_at"] <= t + pd.Timedelta(days=1))]
    pp = posts[(posts["created_at"] > t - pd.Timedelta(days=2 * sw)) & (posts["created_at"] <= t - pd.Timedelta(days=sw) + pd.Timedelta(days=1))]

    f = pd.DataFrame(index=pd.Index(sorted(daily["topic_id"].unique()), name="topic_id"))
    f["volume"] = recent.groupby("topic_id")["posts"].sum()
    f["prev_volume"] = prev.groupby("topic_id")["posts"].sum()
    f["base_mean"] = base.groupby("topic_id")["posts"].mean()
    f["base_std"] = base.groupby("topic_id")["posts"].std()
    f["recent_mean"] = recent.groupby("topic_id")["posts"].mean()
    te = t - pd.Timedelta(days=eng_lag)  # last day whose engagement is final
    recent_e = daily[(daily["day"] > te - pd.Timedelta(days=sw)) & (daily["day"] <= te)]
    prev_e = daily[(daily["day"] > te - pd.Timedelta(days=2 * sw)) & (daily["day"] <= te - pd.Timedelta(days=sw))]
    f["engagement"] = recent_e.groupby("topic_id")["engagement"].sum()  # points + comments
    f["prev_engagement"] = prev_e.groupby("topic_id")["engagement"].sum()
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
    # label = 1 if next-7-day volume >= growth_label_ratio (1.3) x current 7-day volume AND >= min_topic_posts (5).
    # clip(lower=1) avoids "0 -> 1 post" counting as infinite growth; min_posts removes tiny noisy topics.
    return ((nxt >= ratio * cur.clip(lower=1)) & (nxt >= min_posts)).astype(int)


def precision_at_k(score: pd.Series, label: pd.Series, k: int) -> float:
    top = score.sort_values(ascending=False).head(k).index
    return float(label.reindex(top).fillna(0).mean())


def sequence_model(daily: pd.DataFrame, cfg: dict):
    """The shared-LSTM scorer, or None if disabled / JAX not installed."""
    scfg = cfg.get("sequence_model") or {}
    if not scfg.get("enabled", True):
        return None
    try:
        from trends.sequence import SequenceScorer

        return SequenceScorer(daily, scfg, cfg["short_window"], cfg["growth_label_ratio"], cfg["min_topic_posts"],
                              eng_mask_days=int(cfg.get("engagement_unsettled_days", 0)))
    except ImportError as e:
        log.warning("sequence model unavailable (%s) -> skipped", e)
        return None


def unsettled_engagement_days(ingestion: dict | None, count_lag: int | None = None) -> tuple[int, int]:
    """(count lag, days of not-yet-final engagement) from the HN collector config: days are collected at
    `window_end_days_ago` and their engagement is final at `engagement_refresh_days_ago` (no refresh pass =
    collected once, final at the lag). `count_lag` overrides the collection lag (lag ablation)."""
    hn = (ingestion or {}).get("hackernews") or {}
    lag = int(count_lag if count_lag is not None else hn.get("window_end_days_ago", 30))
    final_at = int(hn.get("engagement_refresh_days_ago") or lag)
    return lag, max(0, final_at - lag)


def apply_env_overrides(cfg: dict, ingestion: dict | None = None) -> dict:
    """Experiment switches without editing pipeline.yaml (just experiments / just lag-ablation /
    submit_training.py --env). The values end up in backtest.json, experiments/trends.jsonl and the W&B config."""
    cfg = {**cfg, "sequence_model": dict(cfg.get("sequence_model") or {})}
    lag_env = os.environ.get("TRENDS_COUNT_LAG_DAYS")
    cfg["count_lag_days"], cfg["engagement_unsettled_days"] = unsettled_engagement_days(
        ingestion, int(lag_env) if lag_env else None)
    if os.environ.get("TRENDS_LOGREG_EMBARGO"):
        cfg["logreg_embargo"] = os.environ["TRENDS_LOGREG_EMBARGO"] == "1"
    if os.environ.get("TRENDS_LSTM_USE_HF"):
        cfg["sequence_model"]["use_hf"] = os.environ["TRENDS_LSTM_USE_HF"] == "1"
    return cfg


def epoch_logger(tracker, phase: str):
    """on_epoch callback for SequenceScorer.fit: one W&B point per epoch (lstm/backtest_loss, lstm/refit_loss)."""
    if tracker is None or not tracker.active:
        return None
    return lambda epoch, loss: tracker.log({"epoch": epoch, f"lstm/{phase}_loss": loss})


def backtest(daily, posts, cfg, tracker=None) -> tuple[dict, object | None, object | None]:
    sw, lw, k = cfg["short_window"], cfg["long_window"], cfg["top_k"]
    posts = core_posts(posts)  # features_at() reads authors / communities / platforms from the posts
    first, last = daily["day"].min(), daily["day"].max()
    # as-of dates need sw + lw = 21 days of history (features) and sw = 7 observed days after them (label)
    dates = pd.date_range(first + pd.Timedelta(days=sw + lw), last - pd.Timedelta(days=sw), freq="D", tz="UTC")
    if len(dates) < 4:
        log.warning("only %d backtest dates (need >= 4); collect more days of data first", len(dates))
        return {"n_asof_dates": len(dates), "note": "not enough history for backtest"}, None, None

    rows = []
    eng_lag = int(cfg.get("engagement_unsettled_days", 0))
    for t in dates:
        f = features_at(daily, posts, t, sw, lw, eng_lag)
        f["label"] = future_label(daily, t, sw, cfg["growth_label_ratio"], cfg["min_topic_posts"])
        f["rule_score"] = rule_score(f)
        f["asof"] = t
        rows.append(f.reset_index())
    bt = pd.concat(rows, ignore_index=True).fillna(0)

    # time-ordered split: first 60% of as-of dates train the learned models, rest evaluate everything
    # Split by TIME, not at random: a random split would train on days after the test days (forecasting the past).
    split = dates[int(len(dates) * 0.6)]
    test = bt[bt["asof"] >= split]
    if cfg.get("logreg_embargo", False):
        # same 7-day embargo as the LSTM: drop training dates whose label window (t, t+sw] reaches the test period
        train = bt[bt["asof"] + pd.Timedelta(days=sw) < split]
    else:
        train = bt[bt["asof"] < split]
    model = None
    if train["label"].nunique() == 2:
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        # StandardScaler sits inside the pipeline, so its mean / std are fitted on the training rows only.
        # class_weight="balanced" because only ~15-20 % of (topic, date) rows are positive.
        # Note: unlike the LSTM below, these training dates are not embargoed: labels of the last 7 training dates
        # look into the first test days.
        model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        model.fit(train[FEATURES], train["label"])
        test = test.assign(logreg=model.predict_proba(test[FEATURES])[:, 1])

    # The heuristic baselines need no training; like the learned models they are scored on the test dates only.
    # A random ranking would reach precision = positive_rate_test (the base rate). Growth-based scorers
    # (wow_growth, ma_zscore, rule_score) land BELOW it: a topic that just spiked tends to fall back the next
    # week, so ranking by recent growth favours topics that do not grow 1.3x again. Popularity favours the
    # largest topics, for which another +30 % is hard, so it stays below the base rate too.
    scorers = {"popularity": "volume", "engagement": "log_engagement", "wow_growth": "log_growth",
               "ma_zscore": "ma_zscore", "rule_score": "rule_score"}
    if model is not None:
        scorers["logreg"] = "logreg"

    # primary model: trained on the same early dates (minus an embargo), scored on the test dates
    seq, seq_info = sequence_model(daily, cfg), {"skipped": "disabled or JAX not installed"}
    if seq is not None:
        from trends.sequence import embargoed

        # embargo: keep only training dates t with t + 7 days < split, so no training label window (t, t+7] overlaps
        # the test period
        seq_info = seq.fit(embargoed(list(dates[dates < split]), split, sw),
                           on_epoch=epoch_logger(tracker, "backtest"))
        if seq.model is not None:
            test = test.merge(seq.scores(list(dates[dates >= split])), on=["topic_id", "asof"], how="left")
            test["lstm"] = test["lstm"].fillna(0.0)
            scorers["lstm"] = "lstm"
            # refit on every as-of date with a known label, for ranking the latest day
            # The backtest precision comes from the embargoed fit only; this refit (all dates whose label is known)
            # uses the most recent weeks too and is the model that scores the latest day in main(). Its training info
            # is recorded separately in backtest.json.
            seq_info["refit_all_dates"] = seq.fit(list(dates), on_epoch=epoch_logger(tracker, "refit"))
    res = {}
    for name, col in scorers.items():
        ps = [precision_at_k(g.set_index("topic_id")[col], g.set_index("topic_id")["label"], k)
              for _, g in test.groupby("asof")]
        res[name] = round(float(np.mean(ps)), 4)
    out = {
        "primary_model": "lstm" if "lstm" in scorers else "rule_score",
        "n_asof_dates": len(dates),
        "train_dates": [str(dates[0].date()), str((split - pd.Timedelta(days=1)).date())],
        "test_dates": [str(split.date()), str(dates[-1].date())],
        "positive_rate_test": round(float(test["label"].mean()), 4),
        f"precision_at_{k}": res,
        "lstm": seq_info,
        "logreg_embargo": bool(cfg.get("logreg_embargo", False)),
        "count_lag_days": cfg.get("count_lag_days"),
        "engagement_unsettled_days": eng_lag,
    }
    if model is not None:
        coefs = model[-1].coef_[0]
        out["logreg_coefficients"] = {f: round(float(c), 3) for f, c in zip(FEATURES, coefs)}
    return out, model, (seq if seq is not None and seq.model is not None else None)


def main() -> None:
    from rp_common.cli import apply_cli_args

    apply_cli_args()  # --snapshot-id <sid> (Vertex pipeline) = SNAPSHOT_ID=<sid> (docker compose)
    full_cfg = load_config()
    cfg = apply_env_overrides(full_cfg["trends"], full_cfg.get("ingestion"))
    # TRENDS_EXPERIMENT=<name>: a W&B comparison run; writes experiments/trends_runs/<sid>__<name>/ and leaves the
    # served trends/<sid>/ and trends/LATEST untouched (just experiments)
    experiment = os.environ.get("TRENDS_EXPERIMENT", "").strip()
    remote.pull_latest("topics")
    snapshot_id = resolve_snapshot("topics")
    remote.pull(*(f"topics/{snapshot_id}/{f}" for f in ("manifest.json", "doc_topics.parquet", "topics.json")),
                "warehouse/posts.parquet", "experiments/trends.jsonl")
    try:  # topic-model embeddings -> topic centroids for related topics (trends/related.py)
        remote.pull(f"topics/{snapshot_id}/embeddings.npy")
    except Exception as e:  # noqa: BLE001 - related topics then fall back to keyword overlap
        log.warning("could not pull topics/%s/embeddings.npy: %s", snapshot_id, e)
    out_dir = (stage_dir("experiments/trends_runs", f"{snapshot_id}__{experiment}") if experiment
               else stage_dir("trends", snapshot_id))
    if experiment:
        os.environ.setdefault("WANDB_RUN_NAME", f"trends-{experiment}")
    tracker = Tracker("trends", snapshot_id, config={**cfg, "model_version": MODEL_VERSION,
                                                     "experiment": experiment or None})
    tracker.define_step("lstm/*", "epoch")
    posts = pd.read_parquet(DATA_ROOT / "warehouse" / "posts.parquet")
    dt = pd.read_parquet(DATA_ROOT / "topics" / snapshot_id / "doc_topics.parquet")
    topics = {t["topic_id"]: t for t in json.loads((DATA_ROOT / "topics" / snapshot_id / "topics.json").read_text())}
    posts = posts.merge(dt, on="post_id", how="inner")
    log.info("snapshot_id=%s %d posts, %d topics", snapshot_id, len(posts), len(topics))

    daily = daily_table(posts)
    daily.to_parquet(out_dir / "topic_daily.parquet", index=False)

    bt, model, seq = backtest(daily, posts, cfg, tracker)
    (out_dir / "backtest.json").write_text(json.dumps(bt, indent=2))
    log.info("backtest: %s", json.dumps(bt))
    k = cfg["top_k"]
    prec = bt.get(f"precision_at_{k}", {})
    tracker.summary({f"precision_at_{k}/{name}": v for name, v in prec.items()})
    tracker.summary({"positive_rate_test": bt.get("positive_rate_test"), "n_asof_dates": bt.get("n_asof_dates")})
    tracker.table(f"precision_at_{k}", [{"model": name, f"precision_at_{k}": v} for name, v in prec.items()])

    # ---- rank topics as of the latest day: LSTM probability first, rule_score only as a fallback
    # the latest day has no label yet (its next 7 days are in the future): this is the live forecast
    t = daily["day"].max()
    eng_lag = cfg["engagement_unsettled_days"]
    f = features_at(daily, core_posts(posts), t, cfg["short_window"], cfg["long_window"], eng_lag)
    f["rule_score"] = rule_score(f)
    f["logreg"] = model.predict_proba(f[FEATURES])[:, 1] if model is not None else np.nan
    if seq is not None:
        f["lstm"] = seq.scores([t]).set_index("topic_id")["lstm"].reindex(f.index)
        ranked_by = "lstm"
    else:
        f["lstm"] = np.nan
        ranked_by = "rule_score"
        log.warning("LSTM not available (%s) -> ranking by rule_score", bt.get("lstm", {}).get("skipped", bt.get("note")))
    f = f[f["volume"] >= cfg["min_topic_posts"]].sort_values([ranked_by, "rule_score"], ascending=False)

    def num(v):
        return None if pd.isna(v) else round(float(v), 3)

    # 28-day sparkline (t and the 27 days before it), the same length as the configured LSTM lookback (28)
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
            # trend_score = the value the ranking uses: LSTM P(grow) (0-1), or rule_score in the fallback
            "trend_score": num(r[ranked_by]),
            "confidence": num(r["lstm"]),  # LSTM P(topic grows >= 1.3x in the next 7 days)
            "rule_score": num(r["rule_score"]),
            "logreg_confidence": num(r["logreg"]),
            "volume_7d": int(round(r["volume"])),
            "growth_wow": round(float(np.expm1(r["log_growth"])), 3),
            "unique_authors_7d": int(r["authors"]),
            # engagement of the last 7 days whose engagement is final (ending at engagement_final_until)
            "engagement_7d": int(round(r["engagement"])),
            "engagement_growth_wow": round(float(np.expm1(r["engagement_growth"])), 3),
            "communities_7d": int(r["n_communities"]),
            "cross_platform": bool(r["cross_platform"]),
            "sparkline_28d": s.round().astype(int).tolist(),
            "representative_post_ids": meta.get("representative_post_ids", []),
            "arxiv_ids": meta.get("arxiv_ids", {}),
        })
    payload = {"asof": str(t.date()), "snapshot_id": snapshot_id, "model_version": MODEL_VERSION,
               "count_lag_days": cfg["count_lag_days"],
               "engagement_final_until": str((t - pd.Timedelta(days=eng_lag)).date()),
               "ranked_by": ranked_by, "platforms": posts["platform"].value_counts().to_dict(), "topics": ranked}
    (out_dir / "trends.json").write_text(json.dumps(payload, indent=2))
    # model monitoring (trends/monitoring.py): input drift vs the training period, prediction drift vs the previous
    # run, realized precision@k of earlier rankings whose 7-day outcome is now known. Alerts are WARNING lines
    # "model monitoring: ..." (Cloud Monitoring alert, scripts/setup_alerts.sh). Not for experiment runs.
    monitoring = None
    if not experiment:
        from trends.monitoring import run_monitoring

        monitoring = run_monitoring(
            out_dir, DATA_ROOT / "monitoring", snapshot_id, t, f, ranked, ranked_by, posts, bt, cfg, FEATURES,
            features_at=lambda d: features_at(daily, core_posts(posts), d, cfg["short_window"], cfg["long_window"],
                                              eng_lag),
            label_at=lambda d: future_label(daily, d, cfg["short_window"], cfg["growth_label_ratio"],
                                            cfg["min_topic_posts"]),
            log=log, tracker=tracker, pull=remote.pull, push=remote.push)
    # related topics: semantic similarity of the topic centroids + correlation / lead-lag of the daily series
    # (trends/related.py); served by GET /api/topics/{id}
    from trends.related import write_related_file

    related = write_related_file(out_dir, daily, topics, t, cfg.get("related"), dt["topic_id"].to_numpy(),
                                 DATA_ROOT / "topics" / snapshot_id / "embeddings.npy", log)
    # discussion hot list (trends/hot.py): HN stories + Hugging Face articles of the last 7 days, clustered on their
    # own and ranked by heat; served by GET /api/hot. It describes the present and uses neither the LSTM nor the
    # label, so a failure here must never stop the ranking or the validation gate: no hot.json, a WARNING, go on.
    hot = None
    if not experiment:
        try:
            from trends.hot import write_hot_file

            hot = write_hot_file(out_dir, posts, dt["post_id"].to_numpy(),
                                 DATA_ROOT / "topics" / snapshot_id / "embeddings.npy", t, cfg.get("hot"), log)
        except Exception as e:  # noqa: BLE001 - see above
            log.warning("hot list not written (%s: %s)", type(e).__name__, e)
    if seq is not None:  # the refit-on-all-dates LSTM that produced this ranking
        seq.model.save(out_dir / "lstm.npz", snapshot_id=snapshot_id, model_version=MODEL_VERSION,
                       lookback=seq.lookback, input_platforms=list(seq.platforms),
                       engagement_mask_days=seq.eng_mask_days,
                       topic_ids=[int(x) for x in seq.topics])

    exp_dir = DATA_ROOT / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "trends.jsonl", "a") as fh:
        fh.write(json.dumps({"ts": datetime.now(timezone.utc).isoformat(), "snapshot_id": snapshot_id,
                             "model_version": MODEL_VERSION, "params": cfg, "backtest": bt,
                             "experiment": experiment or None, "wandb_url": tracker.url}) + "\n")

    if experiment:
        remote.push(f"experiments/trends_runs/{snapshot_id}__{experiment}", "experiments/trends.jsonl")
        tracker.finish()
        log.info("experiment %s done (served trends/%s untouched)", experiment, snapshot_id)
        return

    # ---- validation gate (trends/validation.py, thresholds: pipeline.yaml trends.validation): trends/LATEST, which
    # the api serves, moves only if this model passes. TRENDS_PROMOTE=0 (the Vertex AI pipeline): write trends/<sid>/
    # only and leave the gate + promotion to the pipeline's own validate step.
    promote_here = os.environ.get("TRENDS_PROMOTE", "1") != "0"
    validation = None
    if promote_here:
        from trends.validation import run_gate

        validation = run_gate(snapshot_id, bt, cfg, out_dir, DATA_ROOT, log, pull=remote.pull)

    m = Manifest(snapshot_id=snapshot_id, stage="trends",
                 params={**cfg, "model_version": MODEL_VERSION, "ranked_by": ranked_by})
    m.add_parent("topics", snapshot_id)
    m.add_file(out_dir / "topic_daily.parquet", rows=len(daily))
    m.add_file(out_dir / "trends.json", rows=len(ranked))
    m.add_file(out_dir / "backtest.json")
    if validation is not None:
        m.add_file(out_dir / "validation.json")
    if monitoring is not None:
        m.add_file(out_dir / "monitoring.json")
    if related is not None:
        m.add_file(out_dir / "related.json", rows=len(related["topics"]))
    if hot is not None:
        m.add_file(out_dir / "hot.json", rows=len(hot["topics"]))
        if (out_dir / "hot_model.npz").exists():  # topics of the hot list, for the nightly fresh list
            m.add_file(out_dir / "hot_model.npz")
    if seq is not None:
        m.add_file(out_dir / "lstm.npz")
    m.metrics = {"asof": str(t.date()), "n_ranked_topics": len(ranked), "ranked_by": ranked_by, "backtest": bt}
    if monitoring is not None:
        m.metrics["monitoring"] = {"status": monitoring["status"], "alerts": monitoring["alerts"],
                                   "max_feature_psi": monitoring["feature_drift"]["max_psi"],
                                   "score_psi": monitoring["prediction_drift"]["psi"],
                                   "realized": monitoring["realized"]}
    if validation is not None:
        m.metrics["validation"] = {"passed": validation["passed"], "value": validation["value"],
                                   "failed": [c["check"] for c in validation["checks"] if not c["passed"]]}
    write_manifest(m)
    from trends.validation import promote

    passed = validation is not None and validation["passed"]
    promote(snapshot_id, passed, "experiments/trends.jsonl")  # LATEST only if the gate passed
    if not promote_here:
        log.info("TRENDS_PROMOTE=0: trends/%s written; the validate step decides about trends/LATEST", snapshot_id)
    tracker.summary({"validation_passed": passed if promote_here else None})
    if seq is not None:
        tracker.artifact(out_dir / "lstm.npz", name="trends-lstm", type="model",
                         metadata={"snapshot_id": snapshot_id, "model_version": MODEL_VERSION})
    tracker.summary({"ranked_by": ranked_by, "n_ranked_topics": len(ranked)})
    tracker.finish()
    for r in ranked[:5]:
        log.info("#%d %-45s %s=%6.3f vol7d=%3d wow=%+.0f%% authors=%d xplat=%s", r["rank"], (r["label"] or "")[:45],
                 ranked_by, r["trend_score"] or 0.0, r["volume_7d"], 100 * r["growth_wow"], r["unique_authors_7d"],
                 r["cross_platform"])


if __name__ == "__main__":
    main()
