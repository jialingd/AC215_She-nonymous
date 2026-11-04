"""trends.tune: time-ordered train / validation / test split with embargo, and one tuning trial end to end."""
import numpy as np
import pandas as pd

from trends.sequence import SequenceScorer
from trends.tune import base_rate, final_train_dates, mean_precision_at_k, time_split, train_and_score


def _daily(n_topics=12, n_days=160, seed=0):
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=n_days, freq="D", tz="UTC")
    rows = []
    for t in range(n_topics):
        base = 2 + t % 4
        for i, d in enumerate(days):
            v = int(rng.poisson(base * (1 + (i / 80 if t % 3 == 0 else 0))))
            rows.append({"topic_id": t, "day": d, "posts": v, "engagement": 3 * v, "unique_authors": v,
                         "hn": v // 2, "arxiv": v - v // 2, "hf": 0})
    return pd.DataFrame(rows), days


def test_time_split_is_ordered_and_embargoed():
    dates = pd.date_range("2026-01-01", periods=100, freq="D", tz="UTC")
    train, val, test = time_split(dates, sw=7)
    assert train[-1] < val[0] < val[-1] < test[0]
    assert len(val) == 20 and len(test) == 20
    assert all(d + pd.Timedelta(days=7) < val[0] for d in train)  # no training label reaches validation
    fit = final_train_dates(train, val, test, 7)
    assert all(d + pd.Timedelta(days=7) < test[0] for d in fit)
    assert set(train) <= set(fit)


def test_train_and_score_returns_a_precision():
    daily, days = _daily()
    dates = days[21:-7]
    train, val, test = time_split(dates, sw=7)
    sc = SequenceScorer(daily, {"min_train_sequences": 50}, 7, 1.3, 5)
    seen = []
    r = train_and_score(sc, {"epochs": 2, "hidden": 8, "learning_rate": 1e-3, "lookback": 14, "batch_size": 64},
                        train, val, 5, on_epoch=lambda e, loss: seen.append(e))
    assert seen == [1, 2]
    assert sc.lookback == 14
    assert 0.0 <= r["precision"] <= 1.0
    assert 0.0 <= base_rate(sc, val) <= 1.0
    assert 0.0 <= mean_precision_at_k(sc, test, 5) <= 1.0
