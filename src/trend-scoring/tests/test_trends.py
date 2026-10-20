"""Unit tests for the trends container (run inside it: `just test`)."""
import pandas as pd

from trends.main import FEATURES, core_posts, daily_table, features_at, future_label, precision_at_k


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


def test_hf_rows_outside_the_volume_range_do_not_stretch_the_calendar():
    base = [("a1", "arxiv", 0, "2026-10-01", "x", 0), ("a2", "arxiv", 0, "2026-10-03", "y", 0)]
    old_hf = [("hf1", "hf", 0, "2018-11-20", "w", 3), ("hf2", "hf", 0, "2026-12-01", "w", 3)]
    daily = daily_table(_posts(base + old_hf))
    assert daily["day"].min() == pd.Timestamp("2026-10-01", tz="UTC")
    assert daily["day"].max() == pd.Timestamp("2026-10-03", tz="UTC")
    assert daily["hf"].sum() == 0


def test_hf_only_day_inside_range_is_kept_with_zero_volume():
    base = [("a1", "arxiv", 0, "2026-10-01", "x", 0), ("a2", "arxiv", 1, "2026-10-03", "y", 0)]
    daily = daily_table(_posts(base + [("hf1", "hf", 1, "2026-10-02", "w", 4)]))
    row = daily[(daily["topic_id"] == 1) & (daily["day"] == pd.Timestamp("2026-10-02", tz="UTC"))].iloc[0]
    assert row["posts"] == 0 and row["hf"] == 1 and row["hf_upvotes"] == 4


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
