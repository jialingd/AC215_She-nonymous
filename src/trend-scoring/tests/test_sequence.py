# Tests trends.sequence, the shared LSTM scorer: labels, input windows, the train/test embargo, a tiny training run.
# Uses a small synthetic topic x day table built in memory (_daily); no warehouse files, no bucket, no network.
# The training test is skipped if JAX is not installed.
# Run only this file: just test -k test_sequence   (no Docker: just test-local -k test_sequence)
"""Global sequence model (LSTM shared by all topics): data windows, labels, and a tiny training run."""
import numpy as np
import pandas as pd
import pytest

from trends.main import future_label
from trends.sequence import SequenceScorer, embargoed, future_labels, topic_tensor, windows


def _daily(n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=n_days, freq="D", tz="UTC")
    rows = []
    for tid in range(6):
        growing = tid < 2
        for i, d in enumerate(days):
            lam = 1 + (i / 10 if growing and i % 20 > 10 else 0)
            v = int(rng.poisson(lam))
            rows.append({"topic_id": tid, "day": d, "posts": v, "engagement": 5 * v, "unique_authors": v, "hn": v})
    return pd.DataFrame(rows)


# The vectorised LSTM labels must equal main.future_label (same 'will grow' definition for every scorer).
def test_labels_match_main_future_label():
    daily = _daily()
    topics, days, X, vol = topic_tensor(daily)
    y = future_labels(vol, 7, 1.3, 3)
    for i in (10, 25, 40):
        ref = future_label(daily, days[i], 7, 1.3, 3)
        assert np.array_equal(y[:, i], ref.reindex(topics).to_numpy(dtype=np.float32))
    assert np.isnan(y[:, -1]).all()  # last days have no observed future


# Lookback windows have shape [days*topics, lookback, features] and are zero-padded before the first day.
def test_windows_shape_and_padding():
    X = np.arange(2 * 5 * 1, dtype=np.float32).reshape(2, 5, 1)
    w = windows(X, [0, 4], lookback=3)
    assert w.shape == (4, 3, 1)
    assert w[0, :, 0].tolist() == [0, 0, 0]       # topic 0, day 0: zero padding before the first day
    assert w[3, :, 0].tolist() == [7, 8, 9]       # topic 1, days 2..4


# Embargo: a training date is kept only if its 7-day label window ends before the test period (no leakage).
def test_embargo_keeps_train_labels_out_of_test_period():
    dates = pd.date_range("2026-01-01", periods=30, freq="D", tz="UTC")
    split = dates[20]
    kept = embargoed(list(dates[:20]), split, 7)
    assert kept[-1] == dates[12]


# Smoke test: a few epochs train, and scores for 6 topics x 5 days are probabilities in [0, 1].
def test_lstm_trains_and_scores():
    pytest.importorskip("jax")
    daily = _daily(n_days=80)
    sc = SequenceScorer(daily, {"lookback": 14, "hidden": 8, "epochs": 3, "batch_size": 64,
                                "min_train_sequences": 50}, sw=7, ratio=1.3, min_posts=3)
    info = sc.fit(list(sc.days[14:60]))
    assert "train_windows" in info and len(info["loss_by_epoch"]) == 3
    out = sc.scores(list(sc.days[60:65]))
    assert len(out) == 6 * 5 and out["lstm"].between(0, 1).all()
    assert str(out["asof"].dtype).startswith("datetime64")
