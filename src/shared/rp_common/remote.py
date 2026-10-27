"""Shared data store: one Google Cloud Storage bucket that every container reads from and writes to.

    DATA_BUCKET=gs://<bucket>/<prefix>      e.g. gs://unique-voice-511517-b8-researchpulse-data/data

Every pipeline stage PULLS the objects it needs from the bucket into its local working copy
(`$DATA_ROOT`, a cache), runs, and PUSHES its outputs back. The bucket is the hand-off between
containers and the single source of truth; the local folder only avoids re-downloading unchanged files
(objects are compared by MD5). Object names mirror the local layout:

    gs://<bucket>/<prefix>/raw/<sid>/hackernews.jsonl      <->   $DATA_ROOT/raw/<sid>/hackernews.jsonl
    gs://<bucket>/<prefix>/trends/LATEST                   <->   $DATA_ROOT/trends/LATEST

If DATA_BUCKET is not set, pull() / push() do nothing and the stages work on the local folder only
(unit tests, quick local debugging).

Authentication: Application Default Credentials (ADC), no key file needed (MS3):
  * Vertex AI Pipelines / Cloud Run: the service account the job or service runs as (trainer-sa / api-sa);
  * GCP VM: the VM's attached service account (metadata server);
  * your laptop: `gcloud auth application-default login` once; docker-compose mounts ~/.config/gcloud read-only,
    so the containers use the same login;
  * legacy (MS2): a service-account key file named by GOOGLE_APPLICATION_CREDENTIALS (/secrets/<key>.json).
Writers (pipeline stages, trainer-sa) need Storage Object Admin on the bucket, readers (api-sa) Storage Object
Viewer. `just check-gcs` prints which identity is used and checks its read / write access.

`file:///some/folder` is also accepted as DATA_BUCKET (a folder that plays the bucket; used in tests).
"""

from __future__ import annotations

import base64
import hashlib
import os
import shutil
from pathlib import Path

from rp_common.logging_utils import get_logger
from rp_common.versioning import DATA_ROOT

log = get_logger("remote")
_STORE = None


def bucket_url() -> str:
    return os.environ.get("DATA_BUCKET", "").strip().rstrip("/")


def enabled() -> bool:
    return bool(bucket_url())


# Why MD5 here: GCS already stores a base64 MD5 for every object uploaded in one piece and returns it in
# the listing, so "is the cached copy current?" costs one list call and no download. MD5 is only change
# detection for the cache; integrity / lineage in the manifests uses SHA-256 (versioning.file_sha256).
def md5_b64(path: Path) -> str:
    """MD5 of a file, base64-encoded (the format GCS reports for every object)."""
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return base64.b64encode(h.digest()).decode()


def _fix_credentials_path() -> None:
    """GOOGLE_APPLICATION_CREDENTIALS from .env is a path inside the containers (/secrets/<key>.json).

    Running outside Docker (scripts/run_local.sh, notebooks) the same key lives in <repo>/secrets/; an empty value
    means "use the default credentials" (the VM's service account, or `gcloud auth application-default login`).
    """
    # No secret is in code, config or git: only the PATH of the key file is set in .env; the key itself sits in
    # ./secrets/ (git-ignored) and docker-compose mounts it read-only at /secrets. The google-cloud library reads
    # GOOGLE_APPLICATION_CREDENTIALS itself (Application Default Credentials); when the variable is absent, ADC
    # falls back to the VM's attached service account (metadata server) or a `gcloud auth application-default` login.
    key = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    if key is None:
        return
    if not key.strip():
        os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS")
        return
    # A missing key file is not fatal here: the variable is removed so ADC can still try the VM service
    # account. If no credentials exist at all, the error is raised when the storage client is created.
    if not Path(key).exists():
        local = Path(os.environ.get("REPO_ROOT", Path.cwd())) / "secrets" / Path(key).name
        if local.exists():
            os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(local)
        else:
            log.warning("service-account key %s not found -> using default credentials", key)
            os.environ.pop("GOOGLE_APPLICATION_CREDENTIALS")


# --------------------------------------------------------------------------- backends
NO_CREDENTIALS_HINT = (
    "no Google Cloud credentials found. On your laptop run `gcloud auth application-default login` once "
    "(docker-compose mounts ~/.config/gcloud into the containers); on Vertex AI / Cloud Run / a GCP VM the attached "
    "service account is used automatically; or set GOOGLE_APPLICATION_CREDENTIALS to a key file (legacy)."
)


def describe_credentials() -> str:
    """Which identity the GCS client will use, for logs and `just check-gcs`. Never prints a secret."""
    _fix_credentials_path()
    key = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
    try:
        import google.auth

        creds, _ = google.auth.default()
    except Exception as e:  # noqa: BLE001 - only used for a log line
        return f"none ({type(e).__name__}): {NO_CREDENTIALS_HINT}"
    # service-account identities expose their e-mail; a user login (authorized_user) does not
    who = getattr(creds, "service_account_email", None) or getattr(creds, "signer_email", None)
    who = f", {who}" if who and who != "default" else ""
    kind = {"google.oauth2.credentials": "user login",
            "google.oauth2.service_account": "service-account key",
            "google.auth.compute_engine.credentials": "attached service account",
            "google.auth.impersonated_credentials": "impersonated service account"}.get(
        type(creds).__module__, type(creds).__module__)
    source = f"credentials file {Path(key).name}" if key else "Application Default Credentials"
    return f"{source} ({kind}{who})"


class _GCSStore:
    def __init__(self, url: str):
        _fix_credentials_path()
        # Imported only when a gs:// bucket is actually used, so local-only runs and file:// tests never touch GCP.
        from google.cloud import storage

        bucket, _, prefix = url[len("gs://"):].partition("/")
        self.prefix = prefix.strip("/")
        # No credentials are passed explicitly: storage.Client() resolves them via ADC (see _fix_credentials_path).
        from google.auth.exceptions import DefaultCredentialsError

        log.info("bucket %s via %s", url, describe_credentials())
        try:
            # explicit project: a user ADC login carries no project and containers have no gcloud config;
            # on Vertex AI / Cloud Run the project comes from the metadata server if neither is set
            client = storage.Client(project=os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT") or None)
        except DefaultCredentialsError as e:
            raise RuntimeError(NO_CREDENTIALS_HINT) from e
        self.bucket = client.bucket(bucket)
        self.url = url

    def _name(self, rel: str) -> str:
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def list(self, rel: str) -> dict[str, str]:
        """{relative name: md5} for the object `rel` and every object under `rel/`."""
        out = {}
        for b in self.bucket.client.list_blobs(self.bucket, prefix=self._name(rel)):
            name = b.name[len(self.prefix) + 1:] if self.prefix else b.name
            if name == rel or name.startswith(rel + "/"):  # not "raw/S10" when asking for "raw/S1"
                out[name] = b.md5_hash
        return out

    def download(self, rel: str, dest: Path) -> None:
        self.bucket.blob(self._name(rel)).download_to_filename(str(dest))

    def upload(self, src: Path, rel: str) -> None:
        # Whole-object overwrite. A GCS object write is atomic, so a reader sees the old or the new file, never a
        # partially uploaded one.
        self.bucket.blob(self._name(rel)).upload_from_filename(str(src))


class _FolderStore:
    """file:///path - a local folder standing in for the bucket (tests)."""

    def __init__(self, url: str):
        self.root = Path(url[len("file://"):])
        self.url = url

    def list(self, rel: str) -> dict[str, str]:
        p = self.root / rel
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else []
        return {f.relative_to(self.root).as_posix(): md5_b64(f) for f in files}

    def download(self, rel: str, dest: Path) -> None:
        shutil.copyfile(self.root / rel, dest)

    def upload(self, src: Path, rel: str) -> None:
        (self.root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, self.root / rel)


def _store():
    global _STORE
    url = bucket_url()
    # One client per process, rebuilt only if DATA_BUCKET changes (tests switch between folders).
    if _STORE is None or _STORE.url != url:
        if url.startswith("gs://"):
            _STORE = _GCSStore(url)
        elif url.startswith("file://"):
            _STORE = _FolderStore(url)
        else:
            raise ValueError(f"DATA_BUCKET must start with gs:// or file:// (got {url!r})")
    return _STORE


# --------------------------------------------------------------------------- API used by the stages
def pull(*rels: str, root: Path | None = None) -> int:
    """Download objects (a file, or everything under a folder) from the bucket into the local cache.

    Files that are already up to date locally are skipped. Returns the number of files downloaded.
    """
    if not enabled():
        return 0
    root, store, n = root or DATA_ROOT, _store(), 0
    for rel in rels:
        rel = rel.strip("/")
        for name, md5 in store.list(rel).items():
            dest = root / name
            # ./data is only a cache of the bucket: download a file only if it is missing locally or its MD5 differs.
            # This keeps re-runs (and the api's periodic refresh) from re-downloading the large warehouse every time.
            if dest.is_file() and md5_b64(dest) == md5:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            store.download(name, dest)
            n += 1
    if n:
        log.info("pulled %d file(s) from %s (%s)", n, store.url, ", ".join(rels))
    return n


def push(*rels: str, root: Path | None = None) -> int:
    """Upload local files (a file, or everything under a folder) to the bucket; unchanged ones are skipped."""
    if not enabled():
        return 0
    root, store, n = root or DATA_ROOT, _store(), 0
    for rel in rels:
        rel = rel.strip("/")
        p = root / rel
        files = [p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()) if p.is_dir() else []
        if not files:
            continue
        # One listing per folder, then unchanged files are skipped: re-pushing a snapshot is idempotent.
        # push() only adds or overwrites objects and never deletes, so older snapshots stay in the bucket.
        remote = store.list(rel)
        for f in files:
            name = f.relative_to(root).as_posix()
            if remote.get(name) == md5_b64(f):
                continue
            store.upload(f, name)
            n += 1
    if n:
        log.info("pushed %d file(s) to %s (%s)", n, store.url, ", ".join(rels))
    return n


def pull_latest(stage: str, root: Path | None = None) -> str | None:
    """Refresh <stage>/LATEST from the bucket and return the snapshot id it points to (None if there is none)."""
    root = root or DATA_ROOT
    # A pinned SNAPSHOT_ID wins and LATEST is not even fetched, so a re-run reproduces an exact data version
    # even if newer runs exist in the bucket. LATEST is the only mutable object per stage; every normal run
    # writes under a new snapshot id, so earlier snapshot folders are left intact.
    if os.environ.get("SNAPSHOT_ID", "").strip():
        return os.environ["SNAPSHOT_ID"].strip()
    pull(f"{stage}/LATEST", root=root)
    p = root / stage / "LATEST"
    return p.read_text().strip() if p.exists() else None
