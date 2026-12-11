# Tests rp_common.rerun: the snapshot id a Vertex AI training run writes to (the pipeline's resolve-snapshot step).
# A run on the served model's raw data must get a fresh id, so it never writes into the served snapshot's folders
# (Retrain #10 replaced them before its gate failed). The bucket is a local folder (file://), nothing reaches GCP.
# Run only this file: cd src/api-service && uv run --locked --with pytest pytest tests/test_rerun.py
"""rp_common.rerun: fresh snapshot ids for re-runs on unchanged data."""
import json
from datetime import datetime, timezone

import pytest

from rp_common import remote
from rp_common.rerun import base_id, clone_raw, rerun_id, run_snapshot

NOW = datetime(2026, 12, 11, 1, 30, 0, tzinfo=timezone.utc)
S1 = "20261210T033016Z-79aeb6"


@pytest.fixture
def bucket(tmp_path, monkeypatch):
    """A bucket folder with one raw snapshot S1 (raw/LATEST = S1), and an empty local cache as DATA_ROOT."""
    b = tmp_path / "bucket"
    (b / "raw" / S1).mkdir(parents=True)
    (b / "raw" / S1 / "manifest.json").write_text(json.dumps({"snapshot_id": S1, "stage": "raw", "params": {}}))
    (b / "raw" / S1 / "hackernews.jsonl").write_text('{"id": "1"}\n')
    (b / "raw" / "LATEST").write_text(S1)
    monkeypatch.setenv("DATA_BUCKET", f"file://{b}/")
    monkeypatch.delenv("SNAPSHOT_ID", raising=False)
    monkeypatch.setattr(remote, "_STORE", None)
    return b


def _serve(b, sid):
    (b / "trends").mkdir(exist_ok=True)
    (b / "trends" / "LATEST").write_text(sid)


def test_ids():
    assert rerun_id(S1, NOW) == f"{S1}-r20261211013000"
    assert base_id(f"{S1}-r20261211013000") == S1 and base_id(S1) == S1 and base_id(None) == ""
    assert base_id("20261201T053000Z-mlft01") == "20261201T053000Z-mlft01"  # a hand-made id is not a re-run


# New raw data (or no model served yet): the run keeps the raw id and copies nothing.
@pytest.mark.parametrize("served", [None, "20261208T033023Z-d46614"])
def test_new_data_keeps_the_raw_id(bucket, tmp_path, served):
    if served:
        _serve(bucket, served)
    sid, why = run_snapshot(root=tmp_path / "cache", now=NOW)
    assert (sid, why) == (S1, "raw/LATEST")
    assert sorted(p.name for p in (bucket / "raw").iterdir()) == [S1, "LATEST"]


# Same raw data as the served model: a fresh id, raw/<fresh>/ in the bucket with the new id in its manifest, and
# raw/LATEST unchanged. Also when the served model is itself a re-run of that raw snapshot.
@pytest.mark.parametrize("served", [S1, f"{S1}-r20261209000000"])
def test_rerun_on_the_served_data_gets_a_fresh_id(bucket, tmp_path, served):
    _serve(bucket, served)
    sid, why = run_snapshot(root=tmp_path / "cache", now=NOW)
    fresh = f"{S1}-r20261211013000"
    assert sid == fresh and "re-run of" in why
    m = json.loads((bucket / "raw" / fresh / "manifest.json").read_text())
    assert m["snapshot_id"] == fresh and m["params"]["rerun_of"] == S1
    assert (bucket / "raw" / fresh / "hackernews.jsonl").read_text() == '{"id": "1"}\n'
    assert (bucket / "raw" / "LATEST").read_text() == S1


# A pinned id is used as given, unless it is the served model's data.
def test_pinned(bucket, tmp_path):
    _serve(bucket, "20261208T033023Z-d46614")
    assert run_snapshot(S1, root=tmp_path / "c1", now=NOW) == (S1, "pinned")
    _serve(bucket, S1)
    assert run_snapshot(S1, root=tmp_path / "c2", now=NOW)[0] == f"{S1}-r20261211013000"


def test_clone_needs_a_raw_manifest(bucket, tmp_path):
    with pytest.raises(FileNotFoundError, match="manifest"):
        clone_raw("20990101T000000Z-nope00", "x", root=tmp_path / "cache")
