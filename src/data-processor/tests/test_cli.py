# Tests rp_common.cli: the stages accept --snapshot-id on the command line (Vertex pipeline), as an alias of SNAPSHOT_ID.
# Run only this file: just test -k test_cli   (no Docker: just test-local -k test_cli)
"""--snapshot-id <sid> on the command line sets SNAPSHOT_ID; without it nothing changes."""
import os

import pytest

from rp_common.cli import apply_cli_args


@pytest.mark.parametrize("argv, expected", [
    (["--snapshot-id", "S1"], "S1"),
    (["--snapshot-id=S2"], "S2"),
    (["--snapshot-id", "  S3 "], "S3"),                 # stray whitespace from a shell / pipeline parameter
    (["-q", "--snapshot-id", "S4", "--other"], "S4"),   # unknown arguments are ignored
])
def test_snapshot_id_argument_sets_env(monkeypatch, argv, expected):
    monkeypatch.delenv("SNAPSHOT_ID", raising=False)
    apply_cli_args(argv)
    assert os.environ["SNAPSHOT_ID"] == expected


@pytest.mark.parametrize("argv", [[], ["--snapshot-id", ""], ["--snapshot-id", "   "]])
def test_without_snapshot_id_the_environment_is_untouched(monkeypatch, argv):
    monkeypatch.setenv("SNAPSHOT_ID", "FROM_COMPOSE")
    apply_cli_args(argv)
    assert os.environ["SNAPSHOT_ID"] == "FROM_COMPOSE"
