"""One-off import of the Hugging Face Daily Papers backfill into the pipeline (no API calls).

    just import-huggingface          # runs the two steps below in the containers
    docker compose run --rm --no-deps ingestion python -m ingestion.import_huggingface_history
    docker compose run --rm --no-deps -e SNAPSHOT_ID=$(cat data/raw/LATEST) preprocessing

Input : $DATA_ROOT/external/huggingface/daily_papers_v1/day=YYYY-MM-DD.jsonl (pulled from DATA_BUCKET when
        not local), one file per UTC day, made by scripts/huggingface/backfill.py. An empty file means "that
        day was checked, no papers" -- not "not collected yet".
Output: raw/<sid>/huggingface.jsonl in the same record format as the nightly collector
        (ingestion/sources/huggingface.py: record_from_backfill_row(), same shape as _paper_row()) +
        manifest.json (dir, rows, day range), raw/LATEST -> <sid>, and
        state/huggingface_days.json with every day from --start to --end marked done, mirroring
        import_arxiv_history.py / state/arxiv_days.json.

Only the "paper" kind is imported (models/datasets are not backfilled). The whole directory is validated
first (one file per day in range, required fields present, submitted_at matches the day, unique arxiv ids);
nothing is written if that fails. The import refuses to run when state/huggingface_days.json already has
days unless --force.

NOT DONE HERE (by design, agreed for MS2): cross-warehouse dedup against arXiv. preprocessing/main.py's
duplicate_hf_arxiv_paper filter only drops a Hugging Face paper row when the matching "arxiv:<id>" row is in
the SAME snapshot's batch; this import writes a huggingface-only snapshot, so none of these ~18k papers will
be caught even though most of them are already in the arXiv warehouse. That is handled downstream instead:
trends/main.py counts Hugging Face rows as an attention signal only (`hf` / `hf_upvotes` columns of
topic_daily.parquet), never as topic volume, and topic_model leaves them out of the fit sample
(`fit_exclude_hf_papers`), so the overlap does not double-count papers in volume, labels or topics.
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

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

from ingestion.sources.huggingface import day_range, load_done, mark_done, record_from_backfill_row

log = get_logger("import_huggingface")

DEFAULT_DIR = "external/huggingface/daily_papers_v1"
REQUIRED = ("arxiv_id", "title", "summary", "authors", "submitted_at")


def _day_file(dir_path: Path, day: date) -> Path:
    return dir_path / f"day={day.isoformat()}.jsonl"


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def available_range(dir_path: Path) -> tuple[date, date]:
    """First/last day with a file in `dir_path` (filenames are day=YYYY-MM-DD.jsonl)."""
    days = sorted(date.fromisoformat(p.name[len("day="):-len(".jsonl")]) for p in dir_path.glob("day=*.jsonl"))
    if not days:
        raise SystemExit(f"no day=YYYY-MM-DD.jsonl files found in {dir_path}")
    return days[0], days[-1]


def validate(dir_path: Path, start: date, end: date) -> dict:
    """Check every day in [start, end] before anything is written. Returns row count and day count."""
    ids, missing_days, bad = set(), [], []
    n_days = 0
    for day in day_range(start, end):
        path = _day_file(dir_path, day)
        if not path.exists():
            missing_days.append(day.isoformat())
            continue
        n_days += 1
        for row in _rows(path):
            missing_fields = [k for k in REQUIRED if not row.get(k)]
            if missing_fields:
                bad.append(f"{path.name}: row missing {missing_fields}")
                continue
            d = date.fromisoformat(row["submitted_at"][:10])
            if d != day:
                bad.append(f"{path.name}: submitted_at {row['submitted_at']} is not in {day}")
                continue
            aid = row["arxiv_id"]
            if aid in ids:
                bad.append(f"duplicate arxiv_id {aid}")
                continue
            ids.add(aid)
    if missing_days:
        raise ValueError(f"{len(missing_days)} day(s) in {start}..{end} have no file, e.g. {missing_days[:5]}")
    if bad:
        raise ValueError(f"{len(bad)} bad row(s), e.g. {bad[:5]}")
    return {"rows": len(ids), "days": n_days}


def import_history(dir_path: Path, start: date, end: date, root: Path | None = None, force: bool = False,
                   dir_name: str | None = None) -> str:
    """Write the raw snapshot + manifest + state. Returns the new snapshot id."""
    if load_done(root) and not force:
        raise SystemExit("state/huggingface_days.json already lists collected days: the history was "
                         "imported before (use --force to import it again)")
    log.info("validating %s (%s .. %s) ...", dir_path, start, end)
    stats = validate(dir_path, start, end)
    snapshot_id = new_snapshot_id()
    out = stage_dir("raw", snapshot_id, root) / "huggingface.jsonl"
    written = 0
    with open(out, "w") as f:
        for day in day_range(start, end):
            for row in _rows(_day_file(dir_path, day)):
                f.write(json.dumps(record_from_backfill_row(row), ensure_ascii=False) + "\n")
                written += 1
    m = Manifest(snapshot_id=snapshot_id, stage="raw", params={
        "mode": "import",
        "sources": {"huggingface": "history_import"},
        "huggingface_history": {"dir": dir_name or dir_path.name, "start": str(start), "end": str(end), **stats},
    })
    m.add_file(out, rows=written)
    m.metrics = {"huggingface.jsonl": written}
    write_manifest(m, root)
    set_latest("raw", snapshot_id, root)
    mark_done((d.isoformat() for d in day_range(start, end)), root)  # last: only after the snapshot exists
    log.info("raw snapshot %s: %d papers over %d day(s) (%s .. %s); state marks them done",
             snapshot_id, written, stats["days"], start, end)
    return snapshot_id


def lag_boundary(window_end_days_ago: int | None = None, today: date | None = None) -> date:
    """The same `window_end_days_ago` cutoff the nightly collector (and arXiv/HN) uses: importing days newer
    than this would put HF-only days at the recent edge of the warehouse (configs/pipeline.yaml: "otherwise
    the last 30 days of the warehouse would be HF-only"). Reads ingestion.huggingface.daily_papers config."""
    if window_end_days_ago is None:
        cfg = (load_config()["ingestion"].get("huggingface") or {}).get("daily_papers") or {}
        window_end_days_ago = int(cfg.get("window_end_days_ago", 30))
    today = today or datetime.now(timezone.utc).date()
    return today - timedelta(days=window_end_days_ago)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default=DEFAULT_DIR,
                  help=f"path relative to DATA_ROOT (and the bucket); default {DEFAULT_DIR}")
    p.add_argument("--start", type=date.fromisoformat, default=None, help="default: earliest day=... file found")
    p.add_argument("--end", type=date.fromisoformat, default=None,
                  help="default: min(latest day=... file found, today - window_end_days_ago) -- see --no-lag")
    p.add_argument("--no-lag", action="store_true",
                  help="import up to the latest day=... file found even if that is within window_end_days_ago "
                       "of today (recreates the HF-only-recent-days imbalance the lag exists to avoid)")
    p.add_argument("--force", action="store_true", help="import even if state/huggingface_days.json already has days")
    args = p.parse_args(argv)

    remote.pull("state")
    path = DATA_ROOT / args.dir
    if not path.exists() or not any(path.glob("day=*.jsonl")):
        remote.pull(args.dir)
    if not path.exists() or not any(path.glob("day=*.jsonl")):
        raise SystemExit(f"history dir not found: {path} (put the day=*.jsonl files there, or push them to "
                         f"the bucket at <DATA_BUCKET>/{args.dir})")
    auto_start, auto_end = available_range(path)
    start = args.start or auto_start
    if args.end:
        end = args.end
    elif args.no_lag:
        end = auto_end
    else:
        boundary = lag_boundary()
        end = min(auto_end, boundary)
        if end < auto_end:
            log.info("backfill has days up to %s, but window_end_days_ago keeps the warehouse's recent edge "
                     "arXiv/HN-covered too -> importing only up to %s (%d day(s) newer left for a later "
                     "import once arXiv/HN catch up to them; pass --end or --no-lag to override)",
                     auto_end, end, (auto_end - end).days)
    if start > end:
        p.error("--start must be on or before --end")
    snapshot_id = import_history(path, start, end, force=args.force, dir_name=args.dir)
    remote.push(f"raw/{snapshot_id}", "raw/LATEST", "state")
    log.info("done. Next: preprocess it into the warehouse with SNAPSHOT_ID=%s (`just import-huggingface` does this)",
             snapshot_id)


if __name__ == "__main__":
    main()
