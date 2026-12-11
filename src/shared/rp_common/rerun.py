"""The snapshot id a training run writes to (the resolve-snapshot step of the Vertex AI pipeline, MS5).

Every stage names its output after the raw snapshot it starts from: processed/<sid>/, topics/<sid>/, trends/<sid>/.
The topic model and the trends stage write those folders BEFORE the validation gate runs. If a run starts from the same
raw snapshot as the model that is served now (trends/LATEST) -- a forced retrain, a retrain after a code change on the
same day, the gate demo -- it would replace the files of the served snapshot, even when the gate then rejects the new
model (seen in Retrain #10). So such a re-run gets a fresh id, `<raw sid>-r<UTC timestamp>`: the raw snapshot is copied
to raw/<fresh id>/ (raw/LATEST does not move), every stage writes under the fresh id, and only the validate step can
make it the served one. A run on new raw data keeps the raw id, as before.
"""

from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path

from rp_common import remote
from rp_common.logging_utils import get_logger
from rp_common.versioning import DATA_ROOT, resolve_snapshot

log = get_logger("rerun")
RERUN_RE = re.compile(r"-r\d{14}$")


def base_id(snapshot_id: str | None) -> str:
    """The raw snapshot a (re-)run id starts from: `<sid>-r<timestamp>` -> `<sid>`."""
    return RERUN_RE.sub("", (snapshot_id or "").strip())


def rerun_id(snapshot_id: str, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{base_id(snapshot_id)}-r{now:%Y%m%d%H%M%S}"


def served_snapshot(root: Path | None = None) -> str | None:
    """trends/LATEST in the bucket (the snapshot the api serves), or None before the first promoted model."""
    root = root or DATA_ROOT
    remote.pull("trends/LATEST", root=root)
    p = root / "trends" / "LATEST"
    return (p.read_text().strip() or None) if p.exists() else None


def clone_raw(src: str, dst: str, root: Path | None = None) -> Path:
    """Copy raw/<src>/ to raw/<dst>/ (local cache and bucket); the manifest gets the new id and `rerun_of`."""
    root = root or DATA_ROOT
    remote.pull(f"raw/{src}", root=root)
    s, d = root / "raw" / src, root / "raw" / dst
    if not (s / "manifest.json").exists():
        raise FileNotFoundError(f"raw/{src}/manifest.json not found: cannot start a re-run from it")
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(s, d)
    m = json.loads((d / "manifest.json").read_text())
    m["snapshot_id"] = dst
    m.setdefault("params", {})["rerun_of"] = src
    (d / "manifest.json").write_text(json.dumps(m, indent=2, default=str))
    remote.push(f"raw/{dst}", root=root)
    return d


def run_snapshot(pinned: str = "", root: Path | None = None, now: datetime | None = None) -> tuple[str, str]:
    """(snapshot id this run writes, why). The pinned id or raw/LATEST; a fresh re-run id if that is the raw data of
    the served model, so the run can never write into the served snapshot's folders."""
    root = root or DATA_ROOT
    if pinned:
        sid = pinned.strip()
    else:
        remote.pull_latest("raw", root=root)
        sid = resolve_snapshot("raw", root)
    served = served_snapshot(root)
    if served and base_id(served) == base_id(sid):
        fresh = rerun_id(sid, now)
        clone_raw(sid, fresh, root)
        why = f"re-run of {sid}: same raw data as the served model {served}, so it writes under a fresh id"
        log.info("%s -> %s", why, fresh)
        return fresh, why
    return sid, "pinned" if pinned else "raw/LATEST"
