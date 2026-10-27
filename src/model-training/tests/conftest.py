"""Shared pytest setup for the model-training tests.

1. Make `import topic_model.main` work both inside the container (package installed in /opt/venv)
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
