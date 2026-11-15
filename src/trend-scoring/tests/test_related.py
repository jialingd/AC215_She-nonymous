# Tests trends.related: centroids, the centered semantic similarity, the co-movement signal (share, weekday
# cycle, lead-lag) and the related.json payload. Synthetic in-memory data only: no warehouse, no bucket.
# Run only this file: just test -k test_related (no Docker: just test-local -k test_related)
"""Unit tests for related topics (semantic similarity + correlation of the daily series)."""
import numpy as np
import pandas as pd
import pytest

from trends.related import (
    activity_matrix,
    build_related,
    keyword_matrix,
    lagged_correlations,
    semantic_matrix,
    topic_centroids,
)

ASOF = pd.Timestamp("2026-06-30", tz="UTC")


def _daily(series: dict[int, np.ndarray]) -> pd.DataFrame:
    n = len(next(iter(series.values())))
    days = pd.date_range(end=ASOF, periods=n, freq="D", tz="UTC")
    return pd.DataFrame([{"topic_id": t, "day": d, "posts": float(v)}
                         for t, vals in series.items() for d, v in zip(days, vals)])


def _bursty(rng, n, base=20.0):
    """A topic with random multi-day bursts on top of a weekday cycle (weekends are quiet, like arXiv)."""
    level = np.exp(np.cumsum(rng.normal(0, 0.15, n)))
    weekday = np.where(np.arange(n) % 7 >= 5, 0.3, 1.0)
    return rng.poisson(base * level * weekday)


def test_centroids_mean_per_topic_and_skip_outliers():
    emb = np.array([[1, 0], [3, 0], [0, 2], [9, 9]], dtype=np.float32)
    c = topic_centroids(emb, np.array([0, 0, 1, -1]), chunk=2)  # chunked reads give the same means
    assert set(c) == {0, 1}
    np.testing.assert_allclose(c[0], [2, 0]) and np.testing.assert_allclose(c[1], [0, 2])


def test_semantic_is_centered_so_a_shared_direction_does_not_count():
    # all three share a big common component (+10 on dim 0): raw cosine would be ~1 for every pair
    c = {0: np.array([10, 1, 0.]), 1: np.array([10, 0.9, 0.1]), 2: np.array([10, -1, 0.])}
    s = semantic_matrix(c, [0, 1, 2])
    assert s[0, 1] > 0.9 and s[0, 2] < 0  # after centering only the topic-specific direction is compared
    assert np.isnan(semantic_matrix(c, [0, 1, 2, 7])[3, 0])  # a topic without a centroid -> NaN


def test_keyword_fallback_is_jaccard():
    m = keyword_matrix({0: {"keywords": ["a", "b"]}, 1: {"keywords": ["b", "c"]}}, [0, 1])
    assert m[0, 1] == pytest.approx(1 / 3)


def test_shared_weekday_cycle_and_overall_growth_do_not_create_correlation():
    # two independent topics with the same weekday cycle and the same global growth: raw counts correlate,
    # the change of the share must not
    rng = np.random.default_rng(1)
    n = 160
    growth = np.linspace(1, 3, n)
    week = np.where(np.arange(n) % 7 >= 5, 0.3, 1.0)
    a = rng.poisson(30 * growth * week * np.exp(np.cumsum(rng.normal(0, .1, n))))
    b = rng.poisson(30 * growth * week * np.exp(np.cumsum(rng.normal(0, .1, n))))
    other = rng.poisson(200 * growth * week)
    assert np.corrcoef(a, b)[0, 1] > 0.5  # the naive signal is fooled
    x, _ = activity_matrix(_daily({0: a, 1: b, 2: other}), [0, 1, 2], ASOF, 120, 7)
    assert abs(lagged_correlations(x, 0)[0, 0, 1]) < 0.3


def test_lead_lag_is_found_and_signed():
    rng = np.random.default_rng(3)
    n, lag = 200, 5
    a = _bursty(rng, n + lag)
    b = np.roll(a, lag) + rng.poisson(1, n + lag)  # b repeats a's activity 5 days later
    series = {0: a[lag:], 1: b[lag:], 2: _bursty(rng, n), 3: _bursty(rng, n, 200)}
    x, _ = activity_matrix(_daily(series), [0, 1, 2, 3], ASOF, 120, 7)
    lagged = lagged_correlations(x, 10)
    assert int(lagged[:, 0, 1].argmax()) - 10 == lag  # corr(a[t], b[t+5]) is the best: a leads b by 5 days
    assert int(lagged[:, 1, 0].argmax()) - 10 == -lag


def _scenario():
    rng = np.random.default_rng(7)
    n = 200
    driver = _bursty(rng, n + 3)
    series = {
        0: driver[3:],                                   # topic 0 ...
        1: np.roll(driver, 3)[3:] + rng.poisson(1, n),   # ... is followed by topic 1 three days later
        2: _bursty(rng, n),                              # unrelated in time
        3: _bursty(rng, n, 300),                         # a big background topic
        4: rng.poisson(0.05, n),                         # almost silent: no correlation for it
    }
    topics = {-1: {"label": "outliers", "keywords": []},
              **{t: {"label": f"topic {t}", "keywords": [f"k{t}"]} for t in series}}
    # topic 2 means the same as topic 0 (close centroids), everything else is far apart
    cent = {0: np.array([1.0, 0, 0, 0]), 1: np.array([0, 1.0, 0, 0]), 2: np.array([0.95, 0, 0.05, 0]),
            3: np.array([0, 0, 1.0, 0]), 4: np.array([0, 0, 0, 1.0])}
    return _daily(series), topics, cent


def test_build_related_combines_meaning_and_timing():
    daily, topics, cent = _scenario()
    out = build_related(daily, topics, ASOF, {"k": 3}, centroids=cent)
    assert out["semantic_source"] == "embedding_centroids" and out["asof"] == "2026-06-30"
    assert "-1" not in out["topics"] and out["n_topics"] == 5
    rel0 = {r["topic_id"]: r for r in out["topics"]["0"]}
    assert 0 not in rel0                                    # never itself
    assert "similar_meaning" in rel0[2]["reasons"]          # same meaning, different timing
    assert rel0[1]["reasons"] == ["leads"] and rel0[1]["lag_days"] == 3  # topic 0 moves first
    rel1 = {r["topic_id"]: r for r in out["topics"]["1"]}
    assert rel1[0]["reasons"] == ["follows"] and rel1[0]["lag_days"] == -3
    assert all(r["correlation"] is None for r in out["topics"]["4"])  # silent topic: no time signal
    for rows in out["topics"].values():                     # sorted by score, at most k
        assert len(rows) <= 3 and [r["score"] for r in rows] == sorted((r["score"] for r in rows), reverse=True)


def test_build_related_without_embeddings_falls_back_to_keywords():
    daily, topics, _ = _scenario()
    topics[2]["keywords"] = ["k0", "shared"]
    topics[0]["keywords"] = ["k0", "shared", "x"]
    out = build_related(daily, topics, ASOF, {"min_semantic": 0.3})
    assert out["semantic_source"] == "keyword_jaccard"
    assert 2 in {r["topic_id"] for r in out["topics"]["0"]}


def test_write_related_file_uses_embeddings_and_falls_back(tmp_path):
    import json
    import logging

    from trends.related import write_related_file

    daily, topics, _ = _scenario()
    ids = np.array([0, 0, 1, 2, 3, 4, -1])
    emb = np.random.default_rng(0).normal(size=(len(ids), 8)).astype(np.float32)
    np.save(tmp_path / "embeddings.npy", emb)
    log = logging.getLogger("test")
    out = write_related_file(tmp_path, daily, topics, ASOF, {}, ids, tmp_path / "embeddings.npy", log)
    assert out["semantic_source"] == "embedding_centroids"
    assert json.loads((tmp_path / "related.json").read_text())["topics"].keys() == out["topics"].keys()
    # row count mismatch (embeddings from another snapshot) -> keyword fallback, no crash
    out = write_related_file(tmp_path, daily, topics, ASOF, {}, ids[:-1], tmp_path / "embeddings.npy", log)
    assert out["semantic_source"] == "keyword_jaccard"
    assert write_related_file(tmp_path, daily, topics, ASOF, {"enabled": False}, ids, tmp_path / "x.npy", log) is None
