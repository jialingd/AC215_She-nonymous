"""Shared pytest setup for the data-processor tests.

1. Make `import preprocessing.main` work both inside the container (package installed in /opt/venv)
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
@pytest.fixture
def bucket(tmp_path, monkeypatch):
    """A local folder that plays the GCS bucket (DATA_BUCKET=file://...). No cloud, no credentials.

    Setup: point DATA_BUCKET at tmp_path/bucket. Teardown: monkeypatch restores DATA_BUCKET and pytest
    deletes tmp_path, so no test leaks a bucket setting or files into the next one.
    """
    b = tmp_path / "bucket"
    monkeypatch.setenv("DATA_BUCKET", f"file://{b}")
    monkeypatch.delenv("SNAPSHOT_ID", raising=False)
    yield b


@pytest.fixture
def no_bucket(monkeypatch):
    """DATA_BUCKET unset: pull/push are no-ops and everything stays in the local folder."""
    monkeypatch.delenv("DATA_BUCKET", raising=False)
