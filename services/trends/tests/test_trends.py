"""Unit tests for the trends container (run inside it: `just test`)."""
import pandas as pd

from trends.main import future_label, precision_at_k


def test_trend_label_and_precision():
    days = pd.date_range("2026-10-01", periods=14, freq="D", tz="UTC")
    daily = pd.DataFrame({"topic_id": [0] * 14 + [1] * 14, "day": list(days) * 2,
                          "posts": [1] * 7 + [3] * 7 + [2] * 14})
    lab = future_label(daily, days[6], 7, 1.3, 5)
    assert lab[0] == 1 and lab[1] == 0
    assert precision_at_k(pd.Series({0: 2.0, 1: 1.0}), lab, 1) == 1.0
