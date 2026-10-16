"""The shared data store (rp_common.remote) with a local folder standing in for the GCS bucket."""
from rp_common import remote


def test_disabled_without_bucket(tmp_path, monkeypatch):
    monkeypatch.delenv("DATA_BUCKET", raising=False)
    (tmp_path / "x.txt").write_text("1")
    assert not remote.enabled()
    assert remote.push("x.txt", root=tmp_path) == 0 and remote.pull("x.txt", root=tmp_path) == 0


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


def test_prefix_does_not_match_sibling_snapshots(tmp_path, monkeypatch):
    bucket, a, b = tmp_path / "bucket", tmp_path / "a", tmp_path / "b"
    monkeypatch.setenv("DATA_BUCKET", f"file://{bucket}")
    for sid in ("S1", "S10"):
        (a / "raw" / sid).mkdir(parents=True)
        (a / "raw" / sid / "f.txt").write_text(sid)
    remote.push("raw", root=a)
    remote.pull("raw/S1", root=b)
    assert (b / "raw" / "S1" / "f.txt").exists() and not (b / "raw" / "S10").exists()


def test_snapshot_id_env_pins_the_version(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_BUCKET", f"file://{tmp_path / 'bucket'}")
    monkeypatch.setenv("SNAPSHOT_ID", "S7")
    assert remote.pull_latest("raw", root=tmp_path / "c") == "S7"
