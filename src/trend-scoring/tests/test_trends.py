# Tests trends.main: the growth label, precision@k, the topic x day table and the features.
# Uses small posts frames built in memory (_posts); no warehouse files, no bucket, no network.
# Run only this file: just test -k test_trends   (no Docker: just test-local -k test_trends)
"""Unit tests for the trends container (run inside it: `just test`)."""
import pandas as pd

import pytest

from trends.main import (FEATURES, apply_env_overrides, core_posts, daily_table, features_at, future_label,
                         precision_at_k, unsettled_engagement_days)


# A topic whose next-week volume triples is labelled 1, a flat one 0; precision@1 of the right ranking is 1.
def test_trend_label_and_precision():
    days = pd.date_range("2026-10-01", periods=14, freq="D", tz="UTC")
    daily = pd.DataFrame({"topic_id": [0] * 14 + [1] * 14, "day": list(days) * 2,
                          "posts": [1] * 7 + [3] * 7 + [2] * 14})
    lab = future_label(daily, days[6], 7, 1.3, 5)
    assert lab[0] == 1 and lab[1] == 0
    assert precision_at_k(pd.Series({0: 2.0, 1: 1.0}), lab, 1) == 1.0


def _posts(rows):
    """rows: (post_id, platform, topic, day, author, score) -> posts frame as read from the warehouse."""
    return pd.DataFrame([{
        "post_id": pid, "platform": plat, "kind": "paper" if plat != "hn" else "post", "topic_id": tid,
        "created_at": pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=12), "author_hash": a,
        "community": f"{plat}/c", "score": sc, "num_comments": 0, "sample_weight": 1.0,
    } for pid, plat, tid, day, a, sc in rows])


# Hugging Face rows are only an attention signal (hf, hf_upvotes): adding them never changes posts or other volume columns.
def test_hf_is_attention_signal_not_volume():
    base = [("a1", "arxiv", 0, "2026-10-01", "x", 0), ("a2", "arxiv", 0, "2026-10-02", "y", 0),
            ("h1", "hn", 0, "2026-10-02", "z", 10)]
    hf = [("hf1", "hf", 0, "2026-10-02", "x", 7), ("hf2", "hf", 0, "2026-10-02", "w", 5)]
    without, with_hf = daily_table(_posts(base)), daily_table(_posts(base + hf))
    cols = ["posts", "engagement", "unique_authors", "communities", "hn", "arxiv"]
    pd.testing.assert_frame_equal(without[["topic_id", "day", *cols]], with_hf[["topic_id", "day", *cols]])
    day2 = with_hf[with_hf["day"] == pd.Timestamp("2026-10-02", tz="UTC")].iloc[0]
    assert day2["hf"] == 2 and day2["hf_upvotes"] == 12 and day2["posts"] == 2
    assert (without["hf"] == 0).all() and (without["hf_upvotes"] == 0).all()


# HF rows before or after the arXiv/HN date range do not add days to the table.
def test_hf_rows_outside_the_volume_range_do_not_stretch_the_calendar():
    base = [("a1", "arxiv", 0, "2026-10-01", "x", 0), ("a2", "arxiv", 0, "2026-10-03", "y", 0)]
    old_hf = [("hf1", "hf", 0, "2018-11-20", "w", 3), ("hf2", "hf", 0, "2026-12-01", "w", 3)]
    daily = daily_table(_posts(base + old_hf))
    assert daily["day"].min() == pd.Timestamp("2026-10-01", tz="UTC")
    assert daily["day"].max() == pd.Timestamp("2026-10-03", tz="UTC")
    assert daily["hf"].sum() == 0


# A day with only HF activity inside the range keeps its hf counts with posts = 0.
def test_hf_only_day_inside_range_is_kept_with_zero_volume():
    base = [("a1", "arxiv", 0, "2026-10-01", "x", 0), ("a2", "arxiv", 1, "2026-10-03", "y", 0)]
    daily = daily_table(_posts(base + [("hf1", "hf", 1, "2026-10-02", "w", 4)]))
    row = daily[(daily["topic_id"] == 1) & (daily["day"] == pd.Timestamp("2026-10-02", tz="UTC"))].iloc[0]
    assert row["posts"] == 0 and row["hf"] == 1 and row["hf_upvotes"] == 4


# Features are identical with or without HF rows, and HF + arXiv alone does not count as cross-platform.
def test_features_ignore_hf_rows_and_core_posts_drops_them():
    base = [("a1", "arxiv", 0, "2026-10-01", "x", 0), ("a2", "arxiv", 0, "2026-10-02", "y", 0)]
    hf = [("hf1", "hf", 0, "2026-10-02", "w", 7)]
    posts = _posts(base + hf)
    assert set(core_posts(posts)["platform"]) == {"arxiv"}
    t = pd.Timestamp("2026-10-02", tz="UTC")
    f_hf = features_at(daily_table(posts), core_posts(posts), t, 7, 14)
    f_base = features_at(daily_table(_posts(base)), _posts(base), t, 7, 14)
    pd.testing.assert_frame_equal(f_hf[FEATURES], f_base[FEATURES])
    assert f_hf.loc[0, "cross_platform"] == 0.0  # hf + arxiv is not "cross-platform"


# Engagement that is not final yet (the last eng_lag days) never reaches the engagement features, while every
# count (volume, authors, communities) still uses the data up to the as-of date.
def test_engagement_features_use_only_final_days():
    days = [f"2026-10-{d:02d}" for d in range(1, 31)]
    rows = [(f"h{i}", "hn", 0, d, f"u{i}", 10) for i, d in enumerate(days)]
    t = pd.Timestamp("2026-10-30", tz="UTC")
    base = _posts(rows)
    spiked = _posts(rows[:-3] + [(f"x{i}", "hn", 0, d, f"v{i}", 10_000) for i, d in enumerate(days[-3:])])
    f0 = features_at(daily_table(base), base, t, 7, 14, eng_lag=3)
    f1 = features_at(daily_table(spiked), spiked, t, 7, 14, eng_lag=3)
    for col in ("log_engagement", "engagement_growth"):
        assert f0.loc[0, col] == f1.loc[0, col]  # the spike in the last 3 days is invisible
    assert f0.loc[0, "volume"] == f1.loc[0, "volume"] == 7  # counts still end at t
    assert f0.loc[0, "authors"] == f1.loc[0, "authors"]
    no_lag = features_at(daily_table(spiked), spiked, t, 7, 14)  # eng_lag=0: the old behaviour sees the spike
    assert no_lag.loc[0, "log_engagement"] > f1.loc[0, "log_engagement"]
    # the final-engagement window is the 7 days ending at t - 3: 7 posts with 10 points
    assert f1.loc[0, "engagement"] == 70


# Days of not-yet-final engagement = refresh age - collection lag, from the HN collector config.
@pytest.mark.parametrize("hn, override, expected", [
    ({"window_end_days_ago": 7, "engagement_refresh_days_ago": 30}, None, (7, 23)),
    ({"window_end_days_ago": 7, "engagement_refresh_days_ago": 30}, 14, (14, 16)),
    ({"window_end_days_ago": 7, "engagement_refresh_days_ago": 30}, 30, (30, 0)),
    ({"window_end_days_ago": 30}, None, (30, 0)),  # old config: one pass at 30 days, engagement final
    ({}, None, (30, 0)),
])
def test_unsettled_engagement_days(hn, override, expected):
    assert unsettled_engagement_days({"hackernews": hn}, override) == expected


# TRENDS_COUNT_LAG_DAYS simulates another count lag on the same data (the lag 7 / 14 / 30 ablation).
def test_count_lag_override(monkeypatch):
    ing = {"hackernews": {"window_end_days_ago": 7, "engagement_refresh_days_ago": 30}}
    monkeypatch.delenv("TRENDS_COUNT_LAG_DAYS", raising=False)
    assert apply_env_overrides({}, ing)["engagement_unsettled_days"] == 23
    monkeypatch.setenv("TRENDS_COUNT_LAG_DAYS", "14")
    cfg = apply_env_overrides({}, ing)
    assert (cfg["count_lag_days"], cfg["engagement_unsettled_days"]) == (14, 16)
