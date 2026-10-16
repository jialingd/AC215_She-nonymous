"""Ingestion container: collect raw data from every enabled source into a versioned raw snapshot.

Output: data/raw/<snapshot_id>/<source>.jsonl  (one file per source that returned data) + manifest.json

Sources (one module each in `ingestion/sources/`, so every teammate owns one file):

    hackernews      HN Algolia API: stories + comments        (implemented)
    arxiv           arXiv API: new papers in AI/ML categories (collector: TODO, interface ready)
    kaggle          Meta Kaggle: datasets / competitions / notebooks / forum topics (TODO)
    huggingface     Hugging Face Hub: models / datasets / daily papers (TODO)
    google_trends   Google Trends: daily search interest per keyword (TODO; time series, not posts)

The record format each collector must yield is documented in its module and in
src/data-collector/README.md. Modes (INGESTION_MODE or configs/pipeline.yaml):
  auto   collect every enabled source; fall back to the synthetic sample only if nothing came back
  api    like auto, but fail instead of falling back
  sample synthetic sample only (offline demo / tests)
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterable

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
REPO_ROOT = Path(os.environ.get("REPO_ROOT", "/app"))


# --------------------------------------------------------------------------- helpers
def read_sample(path: str) -> list[dict]:
    p = REPO_ROOT / path
    if not p.exists():
        return []
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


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


def needs_sample_fallback(sources: dict, total: int) -> bool:
    """Fall back to the synthetic sample only when no real source is implemented (offline demo).

    If a real source ran - with data, with nothing new (incremental HN when every day is stored), or even
    failed (API down) - the run stays real: synthetic rows must never be mixed into a real warehouse.
    """
    return total == 0 and not any(v in ("api", "empty", "partial", "failed") for v in sources.values())


def main() -> None:
    cfg = load_config()["ingestion"]
    mode = os.environ.get("INGESTION_MODE", cfg["mode"])
    snapshot_id = os.environ.get("SNAPSHOT_ID") or new_snapshot_id()
    out_dir = stage_dir("raw", snapshot_id)
    log.info("snapshot_id=%s mode=%s data_root=%s", snapshot_id, mode, DATA_ROOT)
    m = Manifest(snapshot_id=snapshot_id, stage="raw", params={"mode": mode, **cfg})

    sources, total = ({}, 0) if mode == "sample" else collect_real(cfg, mode, out_dir, m)

    if needs_sample_fallback(sources, total):
        if mode == "api":
            raise SystemExit("INGESTION_MODE=api but no real source returned data")
        log.info("no real data collected -> using bundled SYNTHETIC sample files")
        for name, path in cfg["sample_files"].items():
            n = write_jsonl(read_sample(path), out_dir / f"{name}.jsonl")
            if n:
                m.add_file(out_dir / f"{name}.jsonl", rows=n)
                sources[name] = "sample"
                log.info("%s (sample): wrote %d rows", name, n)

    m.params["sources"] = sources
    m.metrics = {f["name"]: f["rows"] for f in m.files}
    write_manifest(m)
    set_latest("raw", snapshot_id)
    log.info("done. raw snapshot %s sources=%s -> %s", snapshot_id, sources, out_dir)


if __name__ == "__main__":
    main()
