#!/usr/bin/env python3
"""Hugging Face ingestion: Daily Papers + new/trending Models, Datasets, Spaces.

Usage:
    cd huggingFace && python3 collect.py                    # one full collection run
    python3 collect.py --config other_config.yaml
    python3 collect.py --normalize-preview                  # also write a schema-mapped preview

Output (one new versioned snapshot per run, same pattern as services/ingestion):
    data/raw/<snapshot_id>/{daily_papers,models,datasets,spaces}.jsonl
    data/raw/<snapshot_id>/manifest.json
    data/raw/LATEST                                          -> snapshot_id

No API key is required (every endpoint is public/read-only). Set HF_TOKEN in the
environment to raise your rate limit.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Iterable

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))

# Reuse the main pipeline's own versioning/manifest/logging helpers (libs/rp_common)
# instead of reinventing them -- DATA_ROOT must be set before rp_common is imported,
# since rp_common reads it once at import time.
os.environ.setdefault("DATA_ROOT", str(HERE / "data"))
# rp_common lives in src/shared (template layout) or libs/rp_common/src (older layout)
for _p in (REPO_ROOT / "src" / "shared", REPO_ROOT / "libs" / "rp_common" / "src"):
    if (_p / "rp_common" / "__init__.py").exists():
        sys.path.insert(0, str(_p))
        break
from rp_common import DATA_ROOT, Manifest, get_logger, new_snapshot_id, set_latest, stage_dir, write_manifest  # noqa: E402

import yaml  # noqa: E402

import artifacts  # noqa: E402
import normalize  # noqa: E402
import papers  # noqa: E402

log = get_logger("huggingface")


def load_config(path: str | None) -> dict:
    p = Path(path) if path else HERE / "config.yaml"
    with open(p) as f:
        return yaml.safe_load(f)


def write_jsonl(rows: Iterable[dict], path: Path) -> int:
    """Dedup by id (as in services/ingestion). An item found by several searches/tags is
    written once; `matched_queries` lists every query that returned it, so per-query
    counts stay correct (`search_query` keeps the first match for backward compat)."""
    merged: dict[str, dict] = {}
    for r in rows:
        rid = r.get("id")
        if rid is None:
            continue
        q = r.get("search_query")
        if rid not in merged:
            r["matched_queries"] = [q] if q is not None else []
            merged[rid] = r
        elif q is not None and q not in merged[rid]["matched_queries"]:
            merged[rid]["matched_queries"].append(q)
    with open(path, "w") as f:
        for r in merged.values():
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    return len(merged)


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def run(cfg: dict, snapshot_id: str, normalize_preview: bool) -> dict[str, int]:
    out_dir = stage_dir("raw", snapshot_id)
    m = Manifest(snapshot_id=snapshot_id, stage="raw", params=cfg)
    collected: dict[str, int] = {}

    # One failing source must not kill the run (same policy as services/ingestion).
    pcfg = cfg.get("daily_papers", {})
    if pcfg.get("enabled", True):
        try:
            rows = list(papers.collect_daily_papers(pcfg))
            if pcfg.get("search_queries"):
                rows += list(papers.collect_paper_search(pcfg))
            path = out_dir / "daily_papers.jsonl"
            n = write_jsonl(rows, path)
            m.add_file(path, rows=n)
            collected["daily_papers"] = n
            log.info("daily_papers: wrote %d rows", n)
        except Exception as e:  # noqa: BLE001
            log.error("daily_papers collection failed: %s", e)

    acfg = cfg.get("artifacts", {})
    for kind in acfg.get("types", artifacts.ARTIFACT_TYPES):
        rows: list[dict] = []
        try:
            rows += list(artifacts.collect_artifacts(kind, acfg))
        except Exception as e:  # noqa: BLE001
            log.error("%s search/tag collection failed: %s", kind, e)
        if acfg.get("include_trending", True):
            try:
                rows += list(artifacts.collect_trending(kind, acfg))
            except Exception as e:  # noqa: BLE001
                log.error("%s trending collection failed: %s", kind, e)
        try:
            path = out_dir / f"{kind}s.jsonl"
            n = write_jsonl(rows, path)
            m.add_file(path, rows=n)
            collected[f"{kind}s"] = n
            log.info("%ss: wrote %d rows", kind, n)
        except Exception as e:  # noqa: BLE001
            log.error("%s collection failed: %s", kind, e)

    m.metrics = {**collected, "truncated_queries": dict(artifacts.TRUNCATED)}
    write_manifest(m)
    set_latest("raw", snapshot_id)

    if normalize_preview:
        prev_dir = DATA_ROOT / "processed_preview" / snapshot_id
        prev_dir.mkdir(parents=True, exist_ok=True)
        preview: list[dict] = []
        dp_path = out_dir / "daily_papers.jsonl"
        if dp_path.exists():
            rows = [json.loads(l) for l in open(dp_path) if l.strip()]
            preview += normalize.normalize_daily_papers(rows, snapshot_id)
        for kind in acfg.get("types", artifacts.ARTIFACT_TYPES):
            p = out_dir / f"{kind}s.jsonl"
            if p.exists():
                rows = [json.loads(l) for l in open(p) if l.strip()]
                preview += normalize.normalize_artifacts(rows, snapshot_id)
        with open(prev_dir / "posts_preview.jsonl", "w") as f:
            for row in preview:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        log.info("normalize preview: %d rows -> %s", len(preview), prev_dir / "posts_preview.jsonl")

    return collected


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--normalize-preview", action="store_true",
                     help="also write a schema-mapped preview under data/processed_preview/<snapshot_id>/")
    args = ap.parse_args()

    os.environ.setdefault("GIT_COMMIT", _git_commit())
    cfg = load_config(args.config)["huggingface"]
    snapshot_id = os.environ.get("SNAPSHOT_ID") or new_snapshot_id()
    log.info("snapshot_id=%s data_root=%s", snapshot_id, DATA_ROOT)

    collected = run(cfg, snapshot_id, args.normalize_preview)

    if sum(collected.values()) == 0:
        raise SystemExit(
            "Collected 0 rows from every Hugging Face endpoint. This usually means "
            "huggingface.co isn't reachable from here (check for a network/proxy "
            "allowlist) rather than a genuinely empty result -- see README.md."
        )
    log.info("done. snapshot %s -> data/raw/%s (%s)", snapshot_id, snapshot_id, collected)


if __name__ == "__main__":
    main()
