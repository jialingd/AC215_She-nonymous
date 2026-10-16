"""Ingestion container: collect raw data from every enabled source into a versioned raw snapshot.

Output: data/raw/<snapshot_id>/<source>.jsonl  (one file per source that returned data) + manifest.json

Sources (one module each in `ingestion/sources/`, so every teammate owns one file):

    hackernews      HN Algolia API: AI/ML stories, past 3 years up to 30 days ago (implemented)
    arxiv           arXiv API: new papers in AI/ML categories (collector in progress)
    huggingface     Hugging Face Hub: models / datasets / daily papers (collector in progress)
    google_trends   Google Trends: daily search interest per keyword (collector in progress;
                    a time series, not posts)

The record format each collector must yield is documented in its module and in
src/data-collector/README.md. Modes (INGESTION_MODE or configs/pipeline.yaml):
  auto   run every enabled source; a failing or not-yet-implemented source is logged and skipped
  api    like auto, but stop with an error as soon as a source fails
Only real API data is collected; there is no offline sample fallback.

Shared data store: with DATA_BUCKET set, the HN "days done" state is pulled from the GCS bucket first and the
raw snapshot + state are pushed back at the end (rp_common/remote.py).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

from rp_common import remote
from rp_common import (
    DATA_ROOT,
    Manifest,
    get_logger,
    load_config,
    new_snapshot_id,
    set_latest,
    stage_dir,
    write_manifest,
)

from ingestion.sources import SOURCES

log = get_logger("ingestion")


# --------------------------------------------------------------------------- helpers
def write_jsonl(rows: Iterable[dict], path: Path) -> int:
    """Write records, dropping duplicate ids within the snapshot. Returns rows written."""
    seen, n = set(), 0
    with open(path, "w") as f:
        for r in rows:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    if n == 0:
        path.unlink(missing_ok=True)
    return n


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def collect_real(cfg: dict, mode: str, out_dir: Path, m: Manifest) -> tuple[dict, int]:
    """Run every enabled collector. A failing or not-yet-implemented source never stops the run."""
    sources, total = {}, 0
    for name, module in SOURCES.items():
        scfg = cfg.get(name) or {}
        if not scfg.get("enabled", False):
            log.info("%s: disabled in configs/pipeline.yaml -> skipped", name)
            continue
        try:
            n = write_jsonl(module.collect(scfg), out_dir / f"{name}.jsonl")
        except NotImplementedError as e:
            log.warning("%s: collector not implemented yet -> skipped (%s)", name, e)
            sources[name] = "not_implemented"
            continue
        except Exception as e:  # noqa: BLE001 - one failing source must not kill the run
            log.error("%s collection failed: %s", name, e)
            if mode == "api":
                raise
            # keep whatever was written before the failure (incremental collectors already marked it done)
            n = _count_lines(out_dir / f"{name}.jsonl")
            if n:
                m.add_file(out_dir / f"{name}.jsonl", rows=n)
                total += n
            sources[name] = "partial" if n else "failed"
            continue
        if n:
            m.add_file(out_dir / f"{name}.jsonl", rows=n)
            sources[name] = "api"
        else:
            sources[name] = "empty"
        total += n
        log.info("%s: wrote %d rows", name, n)
    return sources, total


def main() -> None:
    cfg = load_config()["ingestion"]
    mode = os.environ.get("INGESTION_MODE", cfg.get("mode", "auto"))
    if mode not in ("auto", "api"):
        raise SystemExit(f"unknown INGESTION_MODE={mode!r} (use auto or api)")
    snapshot_id = os.environ.get("SNAPSHOT_ID") or new_snapshot_id()
    out_dir = stage_dir("raw", snapshot_id)
    log.info("snapshot_id=%s mode=%s data_root=%s", snapshot_id, mode, DATA_ROOT)
    m = Manifest(snapshot_id=snapshot_id, stage="raw", params={"mode": mode, **cfg})

    remote.pull("state")  # which HN days are already collected (incremental runs)
    try:
        sources, total = collect_real(cfg, mode, out_dir, m)
    finally:
        remote.push("state")  # keep the progress of a long backfill even if a source fails
    if total == 0:
        # e.g. a nightly HN run where every day in the window is already stored: downstream stages keep
        # the existing warehouse and simply re-score it
        log.info("no new rows from any source (%s)", sources)

    m.params["sources"] = sources
    m.metrics = {f["name"]: f["rows"] for f in m.files}
    write_manifest(m)
    set_latest("raw", snapshot_id)
    remote.push(f"raw/{snapshot_id}", "raw/LATEST")
    log.info("done. raw snapshot %s sources=%s -> %s", snapshot_id, sources, out_dir)


if __name__ == "__main__":
    main()
