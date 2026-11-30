# Tests trends.sequence, the shared LSTM scorer: labels, input windows, the train/test embargo, a tiny training run.
# The synthetic topic x day tables and the tiny LSTM settings come from fixtures in conftest.py
# (daily, long_daily, tiny_lstm_params); no warehouse files, no bucket, no network.
# The training test is skipped if JAX is not installed.
# Run only this file: just test -k test_sequence   (no Docker: just test-local -k test_sequence)
"""Global sequence model (LSTM shared by all topics): data windows, labels, and a tiny training run."""
import numpy as np
import pandas as pd
import pytest

from trends.main import future_label
from trends.sequence import SequenceScorer, embargoed, future_labels, topic_tensor, windows


# The vectorised LSTM labels must equal main.future_label (same 'will grow' definition for every scorer).
@pytest.mark.parametrize("day_index", [10, 25, 40])
def test_labels_match_main_future_label(daily, day_index):
    topics, days, X, vol = topic_tensor(daily)
    y = future_labels(vol, 7, 1.3, 3)
    ref = future_label(daily, days[day_index], 7, 1.3, 3)
    assert np.array_equal(y[:, day_index], ref.reindex(topics).to_numpy(dtype=np.float32))


def test_last_days_have_no_label(daily):
    _, _, _, vol = topic_tensor(daily)
    assert np.isnan(future_labels(vol, 7, 1.3, 3)[:, -1]).all()  # last days have no observed future


# Lookback windows have shape [days*topics, lookback, features] and are zero-padded before the first day.
def test_windows_shape_and_padding():
    X = np.arange(2 * 5 * 1, dtype=np.float32).reshape(2, 5, 1)
    w = windows(X, [0, 4], lookback=3)
    assert w.shape == (4, 3, 1)
    assert w[0, :, 0].tolist() == [0, 0, 0]  # topic 0, day 0: zero padding before the first day
    assert w[3, :, 0].tolist() == [7, 8, 9]  # topic 1, days 2..4


# Engagement masking zeroes only the engagement feature (index 1) of the last eng_mask_days positions of every
# window; the other features and the earlier positions are untouched.
def test_windows_mask_recent_engagement_only():
    from trends.sequence import ENGAGEMENT

    X = np.ones((2, 6, 3), dtype=np.float32)
    w = windows(X, [5], lookback=4, eng_mask_days=2)
    assert w[:, :2, ENGAGEMENT].tolist() == [[1, 1], [1, 1]] and (w[:, 2:, ENGAGEMENT] == 0).all()
    assert (w[:, :, [0, 2]] == 1).all()
    assert (windows(X, [5], lookback=4, eng_mask_days=10)[:, :, ENGAGEMENT] == 0).all()  # mask >= lookback
    assert (windows(X, [5], lookback=4)[:, :, ENGAGEMENT] == 1).all()  # default: no mask


# With the mask, changing the engagement of the last days does not change the LSTM's input for that as-of date.
def test_scorer_ignores_unsettled_engagement(daily):
    last = daily["day"].max()
    changed = daily.copy()
    changed.loc[changed["day"] > last - pd.Timedelta(days=3), "engagement"] = 1_000
    a = SequenceScorer(daily, {"lookback": 14}, 7, 1.3, 3, eng_mask_days=3)
    b = SequenceScorer(changed, {"lookback": 14}, 7, 1.3, 3, eng_mask_days=3)
    i = a.day_pos[last]
    np.testing.assert_array_equal(windows(a.X, [i], 14, 3), windows(b.X, [i], 14, 3))
    assert not np.array_equal(windows(a.X, [i], 14), windows(b.X, [i], 14))


# Embargo: a training date is kept only if its label window ends before the test period (no leakage).
# The last kept date is split - (horizon + 1) days, so a longer horizon pushes it further back.
@pytest.mark.parametrize("horizon, last_kept", [(7, 12), (3, 16), (14, 5)])
def test_embargo_keeps_train_labels_out_of_test_period(horizon, last_kept):
    dates = pd.date_range("2026-01-01", periods=30, freq="D", tz="UTC")
    kept = embargoed(list(dates[:20]), dates[20], horizon)
    assert kept[-1] == dates[last_kept]


# Smoke test: a tiny LSTM trains for a few epochs, and scores for 6 topics x 5 days are probabilities in [0, 1].
@pytest.mark.smoke
def test_lstm_trains_and_scores(long_daily, tiny_lstm_params):
    pytest.importorskip("jax")
    sc = SequenceScorer(long_daily, tiny_lstm_params, sw=7, ratio=1.3, min_posts=3)
    info = sc.fit(list(sc.days[14:60]))
    assert "train_windows" in info and len(info["loss_by_epoch"]) == tiny_lstm_params["epochs"]
    out = sc.scores(list(sc.days[60:65]))
    assert len(out) == 6 * 5 and out["lstm"].between(0, 1).all()
    assert str(out["asof"].dtype).startswith("datetime64")


def test_lstm_save_load_roundtrip(tmp_path):
    """trends/<sid>/lstm.npz: a loaded model gives the same probabilities as the trained one."""
    import numpy as np

    from trends.sequence import LSTMClassifier

    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 5, 3)).astype(np.float32)
    y = (X[:, -1, 0] > 0).astype(np.float32)
    seen = []
    m = LSTMClassifier(hidden=4, epochs=2, batch_size=16).fit(X, y, on_epoch=lambda e, loss: seen.append(e))
    assert seen == [1, 2]
    path = m.save(tmp_path / "lstm.npz", snapshot_id="test")
    assert path.name == "lstm.npz"
    m2 = LSTMClassifier.load(path)
    assert np.allclose(m.predict_proba(X), m2.predict_proba(X), atol=1e-6)
    assert m2.history == m.history
