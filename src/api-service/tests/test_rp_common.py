"""Unit tests for the shared library rp_common (src/shared), measured together with the api for the 70 % gate.

rp_common is installed into the api's venv (path dependency), so these tests run with the api suite and CI measures
`--cov=api --cov=rp_common`. Nothing here reaches GCP: the bucket is a local folder (file://), Secret Manager and
Weights & Biases are replaced by stand-ins.
"""
import base64
import hashlib
import json
import logging
import os
import re
import sys
import types
from pathlib import Path

import pytest

from rp_common import cli, config, logging_utils, remote, secret_env, tracking, versioning


# ---------------------------------------------------------------- versioning
def test_new_snapshot_id_format():
    sid = versioning.new_snapshot_id()
    assert re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{6}", sid)
    assert sid != versioning.new_snapshot_id()


def test_latest_pointer_and_pinned_snapshot(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAPSHOT_ID", "")
    d = versioning.stage_dir("raw", "S1", root=tmp_path)
    assert d.is_dir() and d == tmp_path / "raw" / "S1"
    versioning.set_latest("raw", "S1", root=tmp_path)
    assert versioning.resolve_snapshot("raw", root=tmp_path) == "S1"
    monkeypatch.setenv("SNAPSHOT_ID", " PINNED ")
    assert versioning.resolve_snapshot("raw", root=tmp_path) == "PINNED"


def test_resolve_snapshot_without_latest_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("SNAPSHOT_ID", "")
    with pytest.raises(FileNotFoundError, match="Run the upstream stage first"):
        versioning.resolve_snapshot("trends", root=tmp_path)


def test_file_sha256(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"x" * 3_000_000)  # more than one 1 MiB chunk
    assert versioning.file_sha256(p) == hashlib.sha256(b"x" * 3_000_000).hexdigest()


def test_manifest_round_trip_with_lineage(tmp_path, monkeypatch):
    monkeypatch.setenv("IMAGE_VERSION", "9.9.9")
    monkeypatch.setenv("GIT_COMMIT", "abc1234")
    parent = versioning.Manifest(snapshot_id="S1", stage="raw")
    out = versioning.stage_dir("raw", "S1", root=tmp_path) / "hn.jsonl"
    out.write_text('{"id": 1}\n')
    parent.add_file(out, rows=1)
    versioning.write_manifest(parent, root=tmp_path)

    child = versioning.Manifest(snapshot_id="S1", stage="processed", params={"k": 1}, metrics={"rows": 1})
    child.add_parent("raw", "S1", root=tmp_path)
    path = versioning.write_manifest(child, root=tmp_path)

    m = json.loads(path.read_text())
    assert m["code_version"] == {"image_version": "9.9.9", "git_commit": "abc1234"}
    assert m["parents"] == [{"stage": "raw", "snapshot_id": "S1", "files": {"hn.jsonl": parent.files[0]["sha256"]}}]
    raw = versioning.read_manifest("raw", "S1", root=tmp_path)
    assert raw["files"][0] | {"sha256": None} == {"name": "hn.jsonl", "sha256": None, "bytes": 10, "rows": 1}


# ---------------------------------------------------------------- remote (bucket = local folder)
@pytest.fixture
def bucket(tmp_path, monkeypatch):
    b = tmp_path / "bucket"
    b.mkdir()
    monkeypatch.setenv("DATA_BUCKET", f"file://{b}/")
    monkeypatch.setenv("SNAPSHOT_ID", "")
    monkeypatch.setattr(remote, "_STORE", None)
    return b


def test_md5_b64_matches_gcs_format(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"hello")
    assert remote.md5_b64(p) == base64.b64encode(hashlib.md5(b"hello").digest()).decode()


def test_pull_push_are_noops_without_bucket(tmp_path, monkeypatch):
    monkeypatch.delenv("DATA_BUCKET", raising=False)
    assert not remote.enabled()
    assert remote.push("raw", root=tmp_path) == 0
    assert remote.pull("raw", root=tmp_path) == 0


def test_push_then_pull_skips_unchanged_files(bucket, tmp_path):
    src = tmp_path / "src"
    versioning.stage_dir("raw", "S1", root=src).joinpath("a.jsonl").write_text("1\n")
    versioning.stage_dir("raw", "S1", root=src).joinpath("b.jsonl").write_text("2\n")
    versioning.set_latest("raw", "S1", root=src)

    assert remote.push("raw", "missing/folder", root=src) == 3   # 2 files + LATEST; a missing folder is skipped
    assert remote.push("raw", root=src) == 0                      # idempotent
    assert (bucket / "raw" / "S1" / "a.jsonl").read_text() == "1\n"

    dst = tmp_path / "dst"
    assert remote.pull("raw/S1", root=dst) == 2
    assert remote.pull("raw/S1", root=dst) == 0                   # cache is current
    (dst / "raw" / "S1" / "a.jsonl").write_text("changed\n")
    assert remote.pull("raw/S1", root=dst) == 1                   # a changed local copy is refreshed
    assert remote.pull("raw/S", root=dst) == 0                    # "raw/S" is not a prefix match of "raw/S1"
    assert remote.pull_latest("raw", root=dst) == "S1"
    assert remote.pull_latest("trends", root=dst) is None


def test_pull_latest_prefers_pinned_snapshot(bucket, tmp_path, monkeypatch):
    monkeypatch.setenv("SNAPSHOT_ID", "PINNED")
    assert remote.pull_latest("raw", root=tmp_path) == "PINNED"


def test_unknown_bucket_scheme_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("DATA_BUCKET", "s3://nope")
    monkeypatch.setattr(remote, "_STORE", None)
    with pytest.raises(ValueError, match="gs:// or file://"):
        remote.pull("raw", root=tmp_path)


def test_fix_credentials_path(tmp_path, monkeypatch):
    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)
    remote._fix_credentials_path()                                     # unset: nothing to do
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ

    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", " ")
    remote._fix_credentials_path()                                     # empty: use ADC
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ

    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "key.json").write_text("{}")
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/secrets/key.json")
    remote._fix_credentials_path()                                     # container path -> repo copy
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == str(tmp_path / "secrets" / "key.json")

    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/secrets/missing.json")
    remote._fix_credentials_path()                                     # nowhere: fall back to ADC
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ


def test_describe_credentials(monkeypatch):
    import google.auth

    monkeypatch.delenv("GOOGLE_APPLICATION_CREDENTIALS", raising=False)

    def no_creds(*a, **k):
        raise RuntimeError("no credentials")

    monkeypatch.setattr(google.auth, "default", no_creds)
    assert remote.describe_credentials().startswith("none (RuntimeError)")

    sa = type("Credentials", (), {"service_account_email": "api@p.iam.gserviceaccount.com"})()
    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (sa, "p"))
    text = remote.describe_credentials()
    assert text.startswith("Application Default Credentials") and "api@p.iam.gserviceaccount.com" in text


# ---------------------------------------------------------------- config / cli / secrets
def test_load_config_explicit_and_fallback(tmp_path):
    p = tmp_path / "pipeline.yaml"
    p.write_text("a: 1\nb: [x, y]\n")
    assert config.load_config(str(p)) == {"a": 1, "b": ["x", "y"]}
    repo_cfg = config.load_config(str(tmp_path / "missing.yaml"))      # falls back to <repo>/configs/pipeline.yaml
    assert isinstance(repo_cfg, dict) and repo_cfg


def test_apply_cli_args(monkeypatch):
    monkeypatch.setenv("SNAPSHOT_ID", "")
    args = cli.apply_cli_args(["--snapshot-id", " S9 ", "--unknown", "x"])
    assert args.snapshot_id == " S9 " and os.environ["SNAPSHOT_ID"] == "S9"
    monkeypatch.setenv("SNAPSHOT_ID", "KEEP")
    cli.apply_cli_args([])
    assert os.environ["SNAPSHOT_ID"] == "KEEP"


def test_load_secret_env(monkeypatch):
    monkeypatch.delenv("REQUIRE_SECRETS", raising=False)
    monkeypatch.setenv("MY_SALT", "already")
    assert secret_env.load_secret_env("MY_SALT")

    monkeypatch.delenv("MY_SALT")
    monkeypatch.setenv("MY_SALT_SECRET", "projects/p/secrets/salt/versions/latest")
    monkeypatch.setattr(secret_env, "_access", lambda ref: " s3cret \n")
    assert secret_env.load_secret_env("MY_SALT")
    assert os.environ["MY_SALT"] == "s3cret"

    monkeypatch.delenv("MY_SALT")
    monkeypatch.delenv("MY_SALT_SECRET")
    assert secret_env.load_secret_env("MY_SALT") is False
    monkeypatch.setenv("REQUIRE_SECRETS", "1")
    with pytest.raises(RuntimeError, match="REQUIRE_SECRETS=1"):
        secret_env.load_secret_env("MY_SALT")


def test_secret_access_via_rest(monkeypatch):
    import google.auth
    import google.auth.transport.requests as gtr

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"payload": {"data": base64.b64encode(b"value").decode()}}

    class Session:
        def __init__(self, creds):
            pass

        def get(self, url, timeout):
            assert url == "https://secretmanager.googleapis.com/v1/projects/p/secrets/s/versions/1:access"
            return Resp()

    monkeypatch.setattr(google.auth, "default", lambda *a, **k: (object(), "p"))
    monkeypatch.setattr(gtr, "AuthorizedSession", Session)
    assert secret_env._access("projects/p/secrets/s/versions/1") == "value"


# ---------------------------------------------------------------- logging
def test_json_logs_enabled(monkeypatch):
    monkeypatch.delenv("K_SERVICE", raising=False)
    monkeypatch.setenv("LOG_FORMAT", "")
    assert not logging_utils.json_logs_enabled()
    monkeypatch.setenv("K_SERVICE", "researchpulse-api")
    assert logging_utils.json_logs_enabled()
    monkeypatch.setenv("LOG_FORMAT", "text")
    assert not logging_utils.json_logs_enabled()
    monkeypatch.setenv("LOG_FORMAT", "JSON")
    assert logging_utils.json_logs_enabled()


def test_json_formatter_extra_fields_and_exception():
    fmt = logging_utils.JsonFormatter("api")
    try:
        raise ValueError("boom")
    except ValueError:
        record = logging.getLogger("t").makeRecord(
            "t", logging.ERROR, __file__, 1, "failed %s", ("x",), sys.exc_info(), extra={"httpRequest": {"status": 500}})
    entry = json.loads(fmt.format(record))
    assert entry["severity"] == "ERROR" and entry["message"] == "failed x" and entry["stage"] == "api"
    assert entry["httpRequest"] == {"status": 500} and "ValueError: boom" in entry["exception"]


@pytest.mark.parametrize("log_format", ["text", "json"])
def test_get_logger_writes_log_file_once(tmp_path, monkeypatch, log_format):
    monkeypatch.setenv("LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("LOG_FORMAT", log_format)
    stage = f"rp-test-{log_format}"
    logger = logging_utils.get_logger(stage)
    assert logging_utils.get_logger(stage) is logger and len(logger.handlers) == 2  # no duplicate handlers
    logger.info("hello")
    for h in logger.handlers:
        h.flush()
    assert "hello" in (tmp_path / "logs" / f"{stage}.log").read_text()
    for h in list(logger.handlers):
        h.close()
        logger.removeHandler(h)


# ---------------------------------------------------------------- tracking (W&B stand-in)
def test_tracker_is_a_noop_without_key(monkeypatch):
    for var in ("WANDB_API_KEY", "WANDB_API_KEY_SECRET", "WANDB_MODE", "REQUIRE_SECRETS"):
        monkeypatch.delenv(var, raising=False)
    tr = tracking.Tracker("trends", "S1", config={"a": 1})
    assert not tr.active and tr.url is None
    tr.define_step("lstm/*", "epoch")
    tr.log({"x": 1})
    tr.summary({"y": 2})
    tr.table("t", [{"a": 1}])
    tr.artifact(Path("missing"), name="m", type="model")
    tr.finish()


class _FakeRun:
    def __init__(self, **kwargs):
        self.kwargs, self.url, self.logged, self.summary = kwargs, "https://wandb.ai/run", [], {}
        self.config, self.metrics, self.artifacts, self.finished = kwargs["config"], [], [], False

    def define_metric(self, name, step_metric=None):
        self.metrics.append((name, step_metric))

    def log(self, data):
        self.logged.append(data)

    def log_artifact(self, art, aliases):
        self.artifacts.append((art, aliases))

    def finish(self):
        self.finished = True


@pytest.fixture
def fake_wandb(monkeypatch):
    mod = types.ModuleType("wandb")
    mod.init = lambda **kwargs: _FakeRun(**kwargs)
    mod.Table = lambda columns, data: {"columns": columns, "data": data}

    class Artifact:
        def __init__(self, name, type, metadata):
            self.name, self.type, self.metadata, self.files = name, type, metadata, []

        def add_file(self, path):
            self.files.append(path)

    mod.Artifact = Artifact
    monkeypatch.setitem(sys.modules, "wandb", mod)
    monkeypatch.setenv("WANDB_API_KEY", "test-key")
    monkeypatch.setenv("WANDB_TAGS", "ms5, ci ,")
    return mod


def test_tracker_logs_to_wandb(fake_wandb, tmp_path):
    tr = tracking.Tracker("trends", "S1", config={"lr": 0.1})
    run = tr.run
    assert tr.active and tr.url == "https://wandb.ai/run"
    assert run.kwargs["tags"] == ["trends", "ms5", "ci"] and run.kwargs["group"] == "S1"
    assert run.config["lr"] == 0.1 and run.config["snapshot_id"] == "S1"
    tr.define_step("lstm/*", "epoch")
    tr.log({"lstm/loss": 0.5})
    tr.summary({"precision_at_5/lstm": 0.7})
    tr.table("scores", [{"scorer": "lstm", "p5": 0.7}])
    weights = tmp_path / "lstm.npz"
    weights.write_bytes(b"0")
    tr.artifact(weights, name="lstm", type="model")
    tr.finish()
    assert run.finished and tr.run is None
    assert ("lstm/*", "epoch") in run.metrics and run.summary == {"precision_at_5/lstm": 0.7}
    assert run.logged[1] == {"scores": {"columns": ["scorer", "p5"], "data": [["lstm", 0.7]]}}
    art, aliases = run.artifacts[0]
    assert art.files == [str(weights)] and aliases == ["latest", "S1"]


def test_tracker_survives_wandb_outage(fake_wandb, monkeypatch):
    def broken(**kwargs):
        raise ConnectionError("wandb down")

    monkeypatch.setattr(fake_wandb, "init", broken)
    assert not tracking.Tracker("trends", "S1").active
