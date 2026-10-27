# Tests the shared data store rp_common.remote (pull/push between the local data/ cache and the GCS bucket).
# No cloud: the `bucket` fixture (conftest.py) sets DATA_BUCKET to file://<tmp_path>/bucket, a local folder that
# plays the bucket, and each 'container' working copy is another tmp_path folder.
# These are integration tests: the cache, the bucket stand-in and the LATEST pointers work together.
# Run only this file: just test -k test_remote   (no Docker: just test-local -k test_remote)
"""The shared data store (rp_common.remote) with a local folder standing in for the GCS bucket."""
import pytest

from rp_common import remote


# Without DATA_BUCKET pull/push are no-ops, so stages and tests work on the local folder only.
def test_disabled_without_bucket(no_bucket, tmp_path):
    (tmp_path / "x.txt").write_text("1")
    assert not remote.enabled()
    assert remote.push("x.txt", root=tmp_path) == 0 and remote.pull("x.txt", root=tmp_path) == 0


# One container's push is visible to another via LATEST; unchanged files (same MD5) are not transferred again.
@pytest.mark.integration
def test_push_then_pull_into_an_empty_cache(bucket, tmp_path):
    a, b = tmp_path / "container_a", tmp_path / "container_b"
    (a / "raw" / "S1").mkdir(parents=True)
    (a / "raw" / "S1" / "hackernews.jsonl").write_text('{"id": "1"}\n')
    (a / "raw" / "LATEST").write_text("S1\n")
    assert remote.push("raw/S1", "raw/LATEST", root=a) == 2
    assert remote.push("raw/S1", "raw/LATEST", root=a) == 0  # unchanged -> nothing uploaded
    # another container with an empty working copy sees the same files
    assert remote.pull_latest("raw", root=b) == "S1"
    assert remote.pull("raw/S1", root=b) == 1
    assert (b / "raw" / "S1" / "hackernews.jsonl").read_text() == '{"id": "1"}\n'
    assert remote.pull("raw/S1", root=b) == 0  # already up to date


# Pulling raw/S1 must not also download raw/S10 (or any other snapshot that only shares the prefix).
@pytest.mark.integration
@pytest.mark.parametrize("wanted, sibling", [("S1", "S10"), ("S1", "S1-old"), ("2026", "20261")])
def test_prefix_does_not_match_sibling_snapshots(bucket, tmp_path, wanted, sibling):
    a, b = tmp_path / "a", tmp_path / "b"
    for sid in (wanted, sibling):
        (a / "raw" / sid).mkdir(parents=True)
        (a / "raw" / sid / "f.txt").write_text(sid)
    remote.push("raw", root=a)
    remote.pull(f"raw/{wanted}", root=b)
    assert (b / "raw" / wanted / "f.txt").exists() and not (b / "raw" / sibling).exists()


# SNAPSHOT_ID overrides the LATEST pointer, so a stage can be re-run on an exact data version.
def test_snapshot_id_env_pins_the_version(bucket, tmp_path, monkeypatch):
    monkeypatch.setenv("SNAPSHOT_ID", "S7")
    assert remote.pull_latest("raw", root=tmp_path / "c") == "S7"
