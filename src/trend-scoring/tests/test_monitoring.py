# Tests trends.monitoring: PSI, topic matching across topic-model runs, realized precision@k, and one full
# run_monitoring cycle over two runs (history files in tmp_path; no bucket, no W&B).
# Run only this file: just test -k test_monitoring (no Docker: just test-local -k test_monitoring)
"""Unit tests for model monitoring (drift + realized precision with delayed labels)."""
import json
import logging

import numpy as np
import pandas as pd
import pytest

from trends.monitoring import map_topics, psi, realized_precision, run_monitoring, settings


def test_psi_is_zero_for_the_same_distribution_and_large_for_a_shift():
    rng = np.random.default_rng(0)
    ref = rng.normal(0, 1, 5000)
    assert psi(ref, rng.normal(0, 1, 5000)) < 0.02
    assert psi(ref, rng.normal(1.5, 1, 5000)) > 0.25
    assert psi(ref, []) is None and psi([1.0], [1.0]) is None  # not enough data -> no verdict
    assert psi(np.zeros(100), np.zeros(50)) == 0.0              # constant reference does not crash
    assert psi(np.zeros(100), np.ones(50)) > 0.25


def test_topics_are_matched_by_member_posts_when_ids_change():
    # the topic model was refit: old topic 7 is now topic 2, old topic 9 dissolved into outliers / many topics
    post_topic = {"a": 2, "b": 2, "c": 2, "d": 5, "e": -1, "f": -1, "g": 1, "h": 3}
    m = map_topics({7: ["a", "b", "c", "d"], 9: ["e", "f", "g", "h"], 4: ["zz"]}, post_topic, 0.5)
    assert m[7] == {"topic_id": 2, "share": 0.75}
    assert m[9]["topic_id"] is None and m[4]["topic_id"] is None


def test_realized_precision_counts_only_matched_topics():
    record = {"snapshot_id": "s1", "asof": "2026-06-01", "ranked_by": "lstm", "top": [
        {"rank": 1, "topic_id": 10, "member_post_ids": ["a", "b"]},
        {"rank": 2, "topic_id": 11, "member_post_ids": ["c", "d"]},
        {"rank": 3, "topic_id": 12, "member_post_ids": ["x"]}]}  # x is gone -> unmatched
    labels = pd.Series({0: 1, 1: 0, 2: 0, 3: 0})
    ev = realized_precision(record, {"a": 0, "b": 0, "c": 1, "d": 1}, labels, settings({}))
    assert ev["n_matched"] == 2 and ev["precision_at_k"] == 0.5 and ev["base_rate"] == 0.25 and ev["lift"] == 2.0
    assert [t["grew"] for t in ev["topics"]] == [1, 0, None]


FEATURES = ["log_volume", "log_growth"]


def _world(n_topics=8, days=60, seed=0):
    rng = np.random.default_rng(seed)
    day = pd.date_range("2026-05-01", periods=days, freq="D", tz="UTC")
    daily = pd.DataFrame([{"topic_id": t, "day": d, "posts": float(rng.poisson(10 + 5 * t))}
                          for t in range(n_topics) for d in day])
    posts = pd.DataFrame([{"post_id": f"p{t}_{i}", "topic_id": t, "created_at": day[i % days]}
                          for t in range(n_topics) for i in range(40)])
    return daily, posts


def _features_at(daily, shift=0.0):
    def f(t):
        rows = daily[daily["day"] <= t].groupby("topic_id")["posts"].sum()
        return pd.DataFrame({"volume": rows, "log_volume": np.log1p(rows) + shift,
                             "log_growth": np.zeros(len(rows)) + shift}).reset_index()
    return f


def _label_at(daily):
    def f(t):  # "grew" = topic id is even (a deterministic stand-in for future_label)
        return pd.Series({int(t_): int(t_ % 2 == 0) for t_ in daily["topic_id"].unique()})
    return f


def _ranked(topic_ids, scores):
    return [{"rank": i + 1, "topic_id": t, "label": f"t{t}", "trend_score": s}
            for i, (t, s) in enumerate(zip(topic_ids, scores))]


CFG = {"short_window": 7, "top_k": 3, "min_topic_posts": 5, "monitoring": {"min_mapped_topics": 2}}
BT = {"train_dates": ["2026-05-15", "2026-06-05"]}


def test_run_monitoring_two_runs_evaluates_the_first_ranking(tmp_path, caplog):
    daily, posts = _world()
    log = logging.getLogger("trends-test")
    hist = tmp_path / "monitoring"
    t1 = pd.Timestamp("2026-06-10", tz="UTC")
    run1 = tmp_path / "run1"
    run1.mkdir()
    # run 1 ranks odd topics on top (they will NOT grow) -> realized precision 0 once evaluated
    live = _features_at(daily)(t1)
    out1 = run_monitoring(run1, hist, "s1", t1, live, _ranked([1, 3, 5], [0.9, 0.8, 0.7]), "lstm", posts, BT,
                          CFG, FEATURES, _features_at(daily), _label_at(daily), log)
    assert out1["realized"] is None and out1["prediction_drift"]["psi"] is None  # nothing to compare yet
    assert out1["feature_drift"]["reference_dates"][0] == "2026-05-15"
    assert json.loads((run1 / "monitoring.json").read_text())["snapshot_id"] == "s1"

    # run 2, 8 days later, features shifted strongly, very different score distribution
    t2 = t1 + pd.Timedelta(days=8)
    run2 = tmp_path / "run2"
    run2.mkdir()
    live2 = _features_at(daily, shift=5.0)(t2)
    caplog.clear()  # only run 2's warnings
    with caplog.at_level(logging.WARNING, logger="trends-test"):
        out2 = run_monitoring(run2, hist, "s2", t2, live2, _ranked([0, 2, 4], [0.1, 0.05, 0.01]), "lstm", posts,
                              BT, CFG, FEATURES, _features_at(daily), _label_at(daily), log)
    assert out2["realized"]["prediction_snapshot_id"] == "s1" and out2["realized"]["precision_at_k"] == 0.0
    assert out2["prediction_drift"]["previous_snapshot_id"] == "s1" and out2["prediction_drift"]["psi"] > 0.25
    assert "log_volume" in out2["feature_drift"]["alert"]
    assert out2["status"] == "warning" and len(out2["alerts"]) >= 3
    assert sum("model monitoring:" in r.message for r in caplog.records) == len(out2["alerts"])

    # a third run must not evaluate s1 again (realized.jsonl remembers it)
    run3 = tmp_path / "run3"
    run3.mkdir()
    out3 = run_monitoring(run3, hist, "s3", t2 + pd.Timedelta(days=1), live, _ranked([0, 2, 4], [.5, .4, .3]),
                          "lstm", posts, BT, CFG, FEATURES, _features_at(daily), _label_at(daily), log)
    assert len((hist / "realized.jsonl").read_text().splitlines()) == 1
    assert [h["prediction_asof"] for h in out3["realized_history"]] == ["2026-06-10"]


def test_monitoring_can_be_disabled(tmp_path):
    daily, posts = _world()
    out = run_monitoring(tmp_path, tmp_path / "m", "s", pd.Timestamp("2026-06-10", tz="UTC"), pd.DataFrame(), [],
                         "lstm", posts, {}, {**CFG, "monitoring": {"enabled": False}}, FEATURES,
                         _features_at(daily), _label_at(daily), logging.getLogger("x"))
    assert out is None and not (tmp_path / "monitoring.json").exists()


@pytest.mark.parametrize("bt", [{}, {"note": "not enough history for backtest"}])
def test_no_backtest_means_no_feature_drift_but_no_crash(tmp_path, bt):
    daily, posts = _world()
    t = pd.Timestamp("2026-06-10", tz="UTC")
    out = run_monitoring(tmp_path, tmp_path / "m", "s", t, _features_at(daily)(t), _ranked([0], [0.5]), "rule_score",
                         posts, bt, CFG, FEATURES, _features_at(daily), _label_at(daily), logging.getLogger("x"))
    assert out["feature_drift"]["max_psi"] is None and out["status"] == "ok"
