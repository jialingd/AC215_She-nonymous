# Tests the shared data store rp_common.remote (pull/push between the local data/ cache and the GCS bucket).
# No cloud: DATA_BUCKET is set to file://<tmp_path>/bucket, a local folder that plays the bucket, and each
# 'container' working copy is another tmp_path folder.
# Run only this file: just test -k test_remote   (no Docker: just test-local -k test_remote)
"""The shared data store (rp_common.remote) with a local folder standing in for the GCS bucket."""
from rp_common import remote


# Without DATA_BUCKET pull/push are no-ops, so stages and tests work on the local folder only.
def test_disabled_without_bucket(tmp_path, monkeypatch):
    monkeypatch.delenv("DATA_BUCKET", raising=False)
    (tmp_path / "x.txt").write_text("1")
    assert not remote.enabled()
    assert remote.push("x.txt", root=tmp_path) == 0 and remote.pull("x.txt", root=tmp_path) == 0


# One container's push is visible to another via LATEST; unchanged files (same MD5) are not transferred again.
def test_push_then_pull_into_an_empty_cache(tmp_path, monkeypatch):
    bucket, a, b = tmp_path / "bucket", tmp_path / "container_a", tmp_path / "container_b"
    monkeypatch.setenv("DATA_BUCKET", f"file://{bucket}")
    (a / "raw" / "S1").mkdir(parents=True)
    (a / "raw" / "S1" / "hackernews.jsonl").write_text('{"id": "1"}\n')
    (a / "raw" / "LATEST").write_text("S1\n")
    assert remote.push("raw/S1", "raw/LATEST", root=a) == 2
    assert remote.push("raw/S1", "raw/LATEST", root=a) == 0          # unchanged -> nothing uploaded
    # another container with an empty working copy sees the same files
    assert remote.pull_latest("raw", root=b) == "S1"
    assert remote.pull("raw/S1", root=b) == 1
    assert (b / "raw" / "S1" / "hackernews.jsonl").read_text() == '{"id": "1"}\n'
    assert remote.pull("raw/S1", root=b) == 0                         # already up to date


# Pulling raw/S1 must not also download raw/S10.
def test_prefix_does_not_match_sibling_snapshots(tmp_path, monkeypatch):
    bucket, a, b = tmp_path / "bucket", tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("DATA_BUCKET", f"file://{bucket}")
    for sid in ("S1", "S10"):
        (a / "raw" / sid).mkdir(parents=True)
        (a / "raw" / sid / "f.txt").write_text(sid)
    remote.push("raw", root=a)
    remote.pull("raw/S1", root=b)
    assert (b / "raw" / "S1" / "f.txt").exists() and not (b / "raw" / "S10").exists()


# SNAPSHOT_ID overrides the LATEST pointer, so a stage can be re-run on an exact data version.
def test_snapshot_id_env_pins_the_version(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_BUCKET", f"file://{tmp_path / 'bucket'}")
    monkeypatch.setenv("SNAPSHOT_ID", "S7")
    assert remote.pull_latest("raw", root=tmp_path / "c") == "S7"
