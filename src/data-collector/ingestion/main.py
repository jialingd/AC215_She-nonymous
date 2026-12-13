"""Ingestion container: collect raw data from every enabled source into a versioned raw snapshot.

Output: data/raw/<snapshot_id>/<source>.jsonl  (one file per source that returned data) + manifest.json

Sources (one module each in `ingestion/sources/`, so every teammate owns one file):

    hackernews      HN Algolia API: AI/ML stories, 2023-09-01 (start_date) up to 7 days ago; a second pass
                    re-fetches the engagement of days that turned 30 days old -> hackernews_engagement.jsonl
    arxiv           arXiv API: every cs.AI / cs.LG paper, same 7-day lag
    huggingface     Hugging Face Hub: daily papers, same 7-day lag
    hf_articles     Hugging Face blog posts and community articles (titles + upvotes), same 7-day lag
After the raw snapshot, every run also writes the FRESH FEED of the hot list (ingestion/fresh.py): the last 8 days of
Hacker News stories and Hugging Face articles with today's numbers, under fresh/<id>/ (not in raw/, not in the warehouse).

The record format each collector must yield is documented in its module and in
src/data-collector/README.md. Modes (INGESTION_MODE or configs/pipeline.yaml):
  auto   run every enabled source; a failing or not-yet-implemented source is logged and skipped
  api    like auto, but stop with an error as soon as a source fails
Only real API data is collected; there is no offline sample fallback.

Shared data store: with DATA_BUCKET set, the "days done" state is pulled from the GCS bucket first; at the end the
raw snapshot + raw/LATEST are pushed, and only after that the state (rp_common/remote.py). A failed run pushes
nothing, so its days are collected again next time.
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
    # Streams the collector's generator straight to disk, so a multi-year backfill is never held in memory.
    # Dedup by id because overlapping queries can return a record twice (e.g. HF daily feed + keyword search).
    seen, n = set(), 0
    with open(path, "w") as f:
        for r in rows:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    if n == 0:
        # No empty files: "file exists" means "source returned data" for the manifest and for preprocessing.
        path.unlink(missing_ok=True)
    return n


def _count_lines(path: Path) -> int:
    if not path.exists():
        return 0
    # Used after a failure: counts the rows the generator had already streamed to disk before the exception.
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
        if hasattr(module, "refresh_engagement"):
            refresh_engagement(name, module, scfg, mode, out_dir, m, sources)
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
            # The per-source status (api / partial / failed / empty / not_implemented) goes into manifest params, so a
            # degraded run is visible in the lineage instead of silently looking complete.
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


def refresh_engagement(name: str, module, scfg: dict, mode: str, out_dir: Path, m: Manifest, sources: dict) -> None:
    """Second pass of a source with engagement (HN): current points / comments of days that are now final,
    written to <name>_engagement.jsonl (applied to the warehouse by preprocessing). Same failure rules as the
    main collection: logged and skipped in auto mode, re-raised in api mode; pending days stay pending."""
    path = out_dir / f"{name}_engagement.jsonl"
    try:
        n = write_jsonl(module.refresh_engagement(scfg), path)
        status = "api" if n else "empty"
    except Exception as e:  # noqa: BLE001 - a failed refresh must not kill the run
        log.error("%s engagement refresh failed: %s", name, e)
        if mode == "api":
            raise
        n = _count_lines(path)
        status = "partial" if n else "failed"
    if n:
        m.add_file(path, rows=n)
        log.info("%s: refreshed engagement of %d stories", name, n)
    sources[f"{name}_engagement"] = status


def push_snapshot_then_state(snapshot_id: str) -> None:
    """Upload raw/<sid> + raw/LATEST, and only then state/ (the per-source "days done" files).

    Collectors mark a day done locally right after its rows are written to raw/<sid>. If state/ reached the bucket
    first and the snapshot upload then failed, those days would count as collected while their rows are missing,
    and no later run would fetch them again. In this order a failure loses nothing: at worst the days are fetched
    twice, and preprocessing deduplicates on post_id. (preprocessing reads only raw/LATEST, so the state must also
    wait for LATEST: rows in a snapshot that LATEST never pointed to never reach the warehouse.)
    """
    remote.push(f"raw/{snapshot_id}", "raw/LATEST")
    remote.push("state")


def main() -> None:
    cfg = load_config()["ingestion"]
    mode = os.environ.get("INGESTION_MODE", cfg.get("mode", "auto"))
    if mode not in ("auto", "api"):
        raise SystemExit(f"unknown INGESTION_MODE={mode!r} (use auto or api)")
    # Ingestion is the only stage that creates the snapshot id; all later stages reuse it. Raw data from live
    # APIs cannot be re-fetched identically, so reproducibility comes from keeping raw/<sid> frozen in the bucket
    # and re-running downstream stages with SNAPSHOT_ID=<sid>.
    snapshot_id = os.environ.get("SNAPSHOT_ID") or new_snapshot_id()
    out_dir = stage_dir("raw", snapshot_id)
    log.info("snapshot_id=%s mode=%s data_root=%s", snapshot_id, mode, DATA_ROOT)
    # The whole ingestion config (filters, thresholds, windows) is recorded with the data it produced.
    m = Manifest(snapshot_id=snapshot_id, stage="raw", params={"mode": mode, **cfg})

    # state/ holds the per-source "days done" files (hackernews / arxiv / huggingface _days.json). The bucket copy is
    # authoritative, so a fresh container or VM continues the incremental collection instead of re-backfilling.
    remote.pull("state")  # which HN days are already collected (incremental runs)
    # If collect_real raises (mode=api), nothing is pushed: no raw snapshot, no LATEST and NO state. The days the
    # collectors marked done locally are then simply fetched again next run. Pushing the state here (as before MS3)
    # would mark days done whose rows never reached the bucket, and they would never be collected again.
    sources, total = collect_real(cfg, mode, out_dir, m)
    if total == 0:
        # e.g. a nightly HN run where every day in the window is already stored: downstream stages keep
        # the existing warehouse and simply re-score it
        log.info("no new rows from any source (%s)", sources)

    m.params["sources"] = sources
    m.metrics = {f["name"]: f["rows"] for f in m.files}
    write_manifest(m)
    # Order matters: manifest first, then LATEST; the push uploads the snapshot folder before raw/LATEST, so
    # the bucket pointer never references a snapshot that is not fully uploaded.
    set_latest("raw", snapshot_id)
    push_snapshot_then_state(snapshot_id)
    log.info("done. raw snapshot %s sources=%s -> %s", snapshot_id, sources, out_dir)
    # The fresh feed of the hot list (ingestion/fresh.py): this week's posts with today's points, in its own
    # fresh/<id>/. It is not part of the raw snapshot, and a failure here must never fail the collection above.
    try:
        from ingestion import fresh

        fresh.run(load_config())
    except Exception as e:  # noqa: BLE001
        log.warning("fresh feed not written (%s: %s) -> the hot list keeps the feed it has", type(e).__name__, e)


if __name__ == "__main__":
    main()
