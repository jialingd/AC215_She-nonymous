# Tests rp_common.secret_env: secrets for runs without .env (Vertex AI) come from Secret Manager.
# No network: the Secret Manager call (_access) is replaced by a fake; only the decision logic is tested.
# Run only this file: just test -k test_secret_env   (no Docker: just test-local -k test_secret_env)
"""When the author-hash salt is read from .env, from Secret Manager, or is missing."""
import os

import pytest

from rp_common import secret_env

NAME = "AUTHOR_HASH_SALT"


@pytest.fixture
def clean_env(monkeypatch):
    """No salt, no secret reference, no REQUIRE_SECRETS: the state of a fresh container."""
    for k in (NAME, f"{NAME}_SECRET", "REQUIRE_SECRETS"):
        monkeypatch.delenv(k, raising=False)
    calls = []
    monkeypatch.setattr(secret_env, "_access", lambda ref: calls.append(ref) or "salt-from-secret-manager\n")
    return calls


def test_value_from_env_wins_and_secret_manager_is_not_called(clean_env, monkeypatch):
    monkeypatch.setenv(NAME, "salt-from-dotenv")
    monkeypatch.setenv(f"{NAME}_SECRET", "projects/p/secrets/s/versions/latest")
    assert secret_env.load_secret_env(NAME) is True
    assert os.environ[NAME] == "salt-from-dotenv" and clean_env == []


def test_secret_reference_is_resolved_and_stripped(clean_env, monkeypatch):
    monkeypatch.setenv(f"{NAME}_SECRET", "projects/p/secrets/author-hash-salt/versions/latest")
    assert secret_env.load_secret_env(NAME) is True
    assert os.environ[NAME] == "salt-from-secret-manager"
    assert clean_env == ["projects/p/secrets/author-hash-salt/versions/latest"]


@pytest.mark.parametrize("require_env, required_arg, raises", [
    ("1", None, True),      # Vertex pipeline: missing secret must stop the run
    ("", None, False),      # local / tests: fall back to the dev salt as before
    ("", True, True),       # explicit argument wins
    ("1", False, False),
])
def test_missing_secret(clean_env, monkeypatch, require_env, required_arg, raises):
    monkeypatch.setenv("REQUIRE_SECRETS", require_env)
    if raises:
        with pytest.raises(RuntimeError, match="REQUIRE_SECRETS"):
            secret_env.load_secret_env(NAME, required=required_arg)
    else:
        assert secret_env.load_secret_env(NAME, required=required_arg) is False
    assert NAME not in os.environ
