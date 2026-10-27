"""Shared pytest setup for the trend-scoring tests.

1. Make `import trends.main` work both inside the container (package installed in /opt/venv)
   and when running from a checkout (`uv run --with pytest pytest tests`).
2. Register the four test types as markers. A test without a type marker is treated as `unit`, so only
   integration / system / smoke tests need an explicit `@pytest.mark.<type>`.
   Select a type with -m, e.g. `just test -m smoke` or `just test -m "not integration"`.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEST_TYPES = {
    "unit": "one function on in-memory inputs (default for unmarked tests)",
    "integration": "several parts together (files on disk, bucket stand-in, chained steps)",
    "system": "the whole service through its public interface (e.g. the REST API over a full snapshot)",
    "smoke": "fast check that something starts and returns output of the right shape",
}


def pytest_configure(config):
    for name, desc in TEST_TYPES.items():
        config.addinivalue_line("markers", f"{name}: {desc}")


def pytest_collection_modifyitems(items):
    for item in items:
        if not any(item.get_closest_marker(t) for t in TEST_TYPES):
            item.add_marker(pytest.mark.unit)


# ---------------------------------------------------------------- fixtures
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def make_daily(n_days=60, seed=0, n_topics=6):
    """Synthetic topic x day table: topics 0-1 have bursts of growth, the others are flat Poisson noise."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2026-01-01", periods=n_days, freq="D", tz="UTC")
    rows = []
    for tid in range(n_topics):
        growing = tid < 2
        for i, d in enumerate(days):
            lam = 1 + (i / 10 if growing and i % 20 > 10 else 0)
            v = int(rng.poisson(lam))
            rows.append({"topic_id": tid, "day": d, "posts": v, "engagement": 5 * v, "unique_authors": v, "hn": v})
    return pd.DataFrame(rows)


@pytest.fixture
def daily():
    """60 days x 6 topics, built in memory (no warehouse, no bucket)."""
    return make_daily(60)


@pytest.fixture
def long_daily():
    """80 days x 6 topics: enough windows to train the tiny LSTM."""
    return make_daily(80)


@pytest.fixture
def tiny_lstm_params():
    """A deliberately tiny LSTM (hidden=8, 3 epochs) so the training smoke test runs in seconds on CPU."""
    return {"lookback": 14, "hidden": 8, "epochs": 3, "batch_size": 64, "min_train_sequences": 50}
