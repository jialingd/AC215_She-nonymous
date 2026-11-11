"""Shared pytest setup for the embedding-tuner tests: import path + the project's test-type markers
(same conventions as the other stages; unmarked tests are `unit`)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

TEST_TYPES = {
    "unit": "one function on in-memory inputs (default for unmarked tests)",
    "integration": "several parts together (files on disk, bucket stand-in, chained steps)",
    "system": "the whole service through its public interface",
    "smoke": "fast check that something starts and returns output of the right shape",
}


def pytest_configure(config):
    for name, desc in TEST_TYPES.items():
        config.addinivalue_line("markers", f"{name}: {desc}")


def pytest_collection_modifyitems(items):
    for item in items:
        if not any(item.get_closest_marker(t) for t in TEST_TYPES):
            item.add_marker(pytest.mark.unit)
