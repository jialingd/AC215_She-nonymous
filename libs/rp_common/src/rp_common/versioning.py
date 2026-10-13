"""Lightweight data versioning.

Every pipeline stage writes its outputs to

    $DATA_ROOT/<stage>/<snapshot_id>/

together with a ``manifest.json`` that records:

* ``snapshot_id``   - the ID shared by every stage of one pipeline run
* ``stage``         - which container produced it
* ``parents``       - the upstream manifests (stage, snapshot_id, sha256) it consumed
* ``files``         - every output file with sha256 + size + row count
* ``params``        - the parameters / config used
* ``code_version``  - container image version + git commit (if provided)

``$DATA_ROOT/<stage>/LATEST`` points to the newest snapshot so downstream stages
can run with no arguments, while ``SNAPSHOT_ID=<id>`` pins an exact data version.
The whole ``data/`` folder can additionally be tracked with DVC (see docs/data_versioning.md).
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DATA_ROOT = Path(os.environ.get("DATA_ROOT", "/app/data"))


def new_snapshot_id() -> str:
    """e.g. 20261013T153000Z-a1b2c3"""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{ts}-{secrets.token_hex(3)}"


def stage_dir(stage: str, snapshot_id: str, root: Path | None = None) -> Path:
    d = (root or DATA_ROOT) / stage / snapshot_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def set_latest(stage: str, snapshot_id: str, root: Path | None = None) -> None:
    (root or DATA_ROOT).joinpath(stage, "LATEST").write_text(snapshot_id + "\n")


def resolve_snapshot(stage: str, root: Path | None = None) -> str:
    """SNAPSHOT_ID env var wins; otherwise the upstream stage's LATEST pointer."""
    pinned = os.environ.get("SNAPSHOT_ID", "").strip()
    if pinned:
        return pinned
    latest = (root or DATA_ROOT) / stage / "LATEST"
    if not latest.exists():
        raise FileNotFoundError(
            f"No snapshot found for stage '{stage}' ({latest}). Run the upstream stage first "
            "or set SNAPSHOT_ID."
        )
    return latest.read_text().strip()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Manifest:
    snapshot_id: str
    stage: str
    params: dict[str, Any] = field(default_factory=dict)
    parents: list[dict[str, Any]] = field(default_factory=list)
    files: list[dict[str, Any]] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    code_version: dict[str, str] = field(
        default_factory=lambda: {
            "image_version": os.environ.get("IMAGE_VERSION", "dev"),
            "git_commit": os.environ.get("GIT_COMMIT", "unknown"),
        }
    )

    def add_file(self, path: Path, rows: int | None = None) -> None:
        self.files.append(
            {
                "name": path.name,
                "sha256": file_sha256(path),
                "bytes": path.stat().st_size,
                "rows": rows,
            }
        )

    def add_parent(self, stage: str, snapshot_id: str, root: Path | None = None) -> None:
        parent = read_manifest(stage, snapshot_id, root)
        self.parents.append(
            {
                "stage": stage,
                "snapshot_id": snapshot_id,
                "files": {f["name"]: f["sha256"] for f in parent.get("files", [])},
            }
        )


def write_manifest(m: Manifest, root: Path | None = None) -> Path:
    out = stage_dir(m.stage, m.snapshot_id, root) / "manifest.json"
    out.write_text(json.dumps(asdict(m), indent=2, default=str))
    return out


def read_manifest(stage: str, snapshot_id: str, root: Path | None = None) -> dict[str, Any]:
    p = (root or DATA_ROOT) / stage / snapshot_id / "manifest.json"
    return json.loads(p.read_text())
