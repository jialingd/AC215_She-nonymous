# Tests how rp_common.remote picks GCS credentials (MS3: no JSON key, Application Default Credentials).
# No network and no real credentials: a fake `authorized_user` file (what `gcloud auth application-default
# login` writes) is enough for google.auth to load; nothing is sent anywhere.
# Run only this file: just test -k test_credentials   (no Docker: just test-local -k test_credentials)
"""Credential selection in rp_common.remote: key file (legacy) vs ADC, and no secret ever logged."""
import json
import os

import pytest

from rp_common import remote


# An empty or missing key path is not an error: the variable is dropped so ADC (service account / gcloud login) is used.
@pytest.mark.parametrize("value", ["", "   ", "/secrets/does-not-exist.json"])
def test_empty_or_missing_key_falls_back_to_adc(value, tmp_path, monkeypatch):
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", value)
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))  # no secrets/ folder here either
    remote._fix_credentials_path()
    assert "GOOGLE_APPLICATION_CREDENTIALS" not in os.environ


# MS2 layout outside Docker: /secrets/<key>.json from .env is mapped to <repo>/secrets/<key>.json.
def test_container_key_path_is_mapped_to_the_checkout(tmp_path, monkeypatch):
    (tmp_path / "secrets").mkdir()
    (tmp_path / "secrets" / "k.json").write_text("{}")
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", "/secrets/k.json")
    monkeypatch.setenv("REPO_ROOT", str(tmp_path))
    remote._fix_credentials_path()
    assert os.environ["GOOGLE_APPLICATION_CREDENTIALS"] == str(tmp_path / "secrets" / "k.json")


# The log line names the credential source and kind, but never the secret values inside the file.
def test_describe_credentials_never_prints_secrets(tmp_path, monkeypatch):
    adc = tmp_path / "application_default_credentials.json"
    adc.write_text(json.dumps({"type": "authorized_user", "client_id": "cid.apps.example",
                               "client_secret": "SECRET-123", "refresh_token": "REFRESH-456"}))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(adc))
    text = remote.describe_credentials()
    assert "application_default_credentials.json" in text and "user login" in text
    assert "SECRET-123" not in text and "REFRESH-456" not in text
