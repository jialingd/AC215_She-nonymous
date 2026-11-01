"""Secrets from Google Secret Manager, for runs that have no .env (Vertex AI Pipelines, Cloud Run).

A stage asks for a secret by its environment-variable name, e.g. load_secret_env("AUTHOR_HASH_SALT"):

  * the variable already has a value (docker compose reads .env)  -> nothing happens;
  * otherwise <NAME>_SECRET names a Secret Manager version, e.g.
    AUTHOR_HASH_SALT_SECRET=projects/<project>/secrets/author-hash-salt/versions/latest
    -> the value is read with the job's own identity (ADC: trainer-sa on Vertex AI) and put into os.environ.

So the secret never appears in the pipeline spec, the Vertex console or git: only its resource name does.
The reading service account needs roles/secretmanager.secretAccessor on that secret.
With REQUIRE_SECRETS=1 (set by the Vertex pipeline) a missing secret is an error instead of a silent fallback.
"""
from __future__ import annotations

import base64
import os

from rp_common.logging_utils import get_logger

log = get_logger("secrets")


def _access(ref: str) -> str:
    """Payload of a Secret Manager secret version, via the REST API (no extra client library needed)."""
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    r = AuthorizedSession(creds).get(f"https://secretmanager.googleapis.com/v1/{ref}:access", timeout=30)
    r.raise_for_status()
    return base64.b64decode(r.json()["payload"]["data"]).decode("utf-8")


def load_secret_env(name: str, required: bool | None = None) -> bool:
    """Make sure os.environ[name] is set; return True if a value is available. Never logs the value."""
    if required is None:
        required = os.environ.get("REQUIRE_SECRETS") == "1"
    if os.environ.get(name):
        return True
    ref = os.environ.get(f"{name}_SECRET", "").strip()
    if ref:
        os.environ[name] = _access(ref).strip()
        log.info("%s loaded from Secret Manager (%s)", name, ref.split("/versions/")[0])
        return True
    if required:
        raise RuntimeError(f"{name} is not set and no {name}_SECRET is given (REQUIRE_SECRETS=1)")
    return False
