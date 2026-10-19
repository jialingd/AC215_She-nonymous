#!/usr/bin/env python3
"""Backfill the Hugging Face Daily Papers feed over a date range, one file per day.

Usage (from huggingFace/):
    python3 backfill.py                                   # last 3 years, up to yesterday (UTC)
    python3 backfill.py --start 2023-10-16 --end 2026-10-15
    python3 backfill.py --status                          # coverage report only, no requests

Output:
    data/backfill/daily_papers/day=YYYY-MM-DD.jsonl   one row per paper; an EMPTY file means the
                                                      feed had no papers that day (e.g. weekends)
    data/backfill/daily_papers/_failures.json         days that failed in the last run
    data/backfill/daily_papers/_runs/<run_id>.json    rp_common manifest for each run

Crash-safe and resumable: a day is written (tmp file + atomic rename) only after all of its
pages succeed, and days that already have a file are skipped. After a crash, Ctrl-C or a
failed day, just re-run the same command. --overwrite re-fetches days that exist.

Point-in-time note: upvotes / comments are the values at collection time, not at posting
time. Every row carries `collected_at` so later analysis can tell them apart.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("DATA_ROOT", str(HERE / "data"))
# rp_common lives in src/shared (template layout) or libs/rp_common/src (older layout)
for _p in (REPO_ROOT / "src" / "shared", REPO_ROOT / "libs" / "rp_common" / "src"):
    if (_p / "rp_common" / "__init__.py").exists():
        sys.path.insert(0, str(_p))
        break
from rp_common import DATA_ROOT, Manifest, get_logger, new_snapshot_id  # noqa: E402

import papers  # noqa: E402

log = get_logger("hf-backfill")
OUT = DATA_ROOT / "backfill" / "daily_papers"


def day_path(day: dt.date) -> Path:
    return OUT / f"day={day.isoformat()}.jsonl"


def days_newest_first(start: dt.date, end: dt.date):
    d = end
    while d >= start:
        yield d
        d -= dt.timedelta(days=1)


def years_ago(day: dt.date, n: int) -> dt.date:
    try:
        return day.replace(year=day.year - n)
    except ValueError:  # Feb 29
        return day.replace(year=day.year - n, day=28)


def write_day(day: dt.date, rows: list[dict]) -> None:
    path = day_path(day)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    os.replace(tmp, path)  # atomic: a day file is either complete or absent


def coverage(start: dt.date, end: dt.date) -> dict:
    days = list(days_newest_first(start, end))
    done = [d for d in days if day_path(d).exists()]
    empty = [d for d in done if day_path(d).stat().st_size == 0]
    n_papers = 0
    for d in done:
        with open(day_path(d)) as f:
            n_papers += sum(1 for line in f if line.strip())
    fail_file = OUT / "_failures.json"
    failures = json.loads(fail_file.read_text()) if fail_file.exists() else {}
    return {
        "range": f"{start} -> {end}",
        "days_in_range": len(days),
        "days_done": len(done),
        "days_missing": len(days) - len(done),
        "days_with_papers": len(done) - len(empty),
        "days_empty": len(empty),
        # the feed doesn't publish on weekends; an empty WEEKDAY is worth a look
        "empty_weekdays": sorted(d.isoformat() for d in empty if d.weekday() < 5),
        "papers": n_papers,
        "failed_in_last_run": sorted(failures),
    }


def parse_args() -> argparse.Namespace:
    today = dt.datetime.now(dt.timezone.utc).date()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", type=dt.date.fromisoformat, default=years_ago(today, 3),
                    help="first day, YYYY-MM-DD (default: 3 years ago)")
    ap.add_argument("--end", type=dt.date.fromisoformat, default=today - dt.timedelta(days=1),
                    help="last day, YYYY-MM-DD (default: yesterday, UTC)")
    ap.add_argument("--overwrite", action="store_true", help="re-fetch days that already have a file")
    ap.add_argument("--sleep", type=float, default=0.3, help="seconds between days (politeness)")
    ap.add_argument("--page-size", type=int, default=100)
    ap.add_argument("--max-pages-per-day", type=int, default=5)
    ap.add_argument("--status", action="store_true", help="print coverage for the range and exit")
    args = ap.parse_args()
    if args.start > args.end:
        ap.error("--start is after --end")
    return args


def main() -> None:
    args = parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.status:
        print(json.dumps(coverage(args.start, args.end), indent=2))
        return

    run_id = new_snapshot_id()
    todo = [d for d in days_newest_first(args.start, args.end) if args.overwrite or not day_path(d).exists()]
    log.info("run %s: %s -> %s, %d days to fetch (%s already done)", run_id, args.start, args.end,
             len(todo), "re-fetching" if args.overwrite else "skipping")

    m = Manifest(snapshot_id=run_id, stage="backfill_daily_papers",
                 params={k: (v.isoformat() if isinstance(v, dt.date) else v) for k, v in vars(args).items()})
    failures: dict[str, str] = {}
    truncated: list[str] = []
    fetched = n_rows = mismatched = 0
    t0 = time.time()
    try:
        for i, day in enumerate(todo, 1):
            iso = day.isoformat()
            try:
                rows, was_truncated = papers.collect_papers_for_date(iso, args.page_size, args.max_pages_per_day)
            except Exception as e:  # noqa: BLE001 -- record and move on; re-run retries it
                failures[iso] = str(e)[:300]
                log.error("%s: failed (%s) -- will be retried on the next run", iso, str(e)[:120])
                continue
            collected_at = dt.datetime.now(dt.timezone.utc).isoformat()
            for r in rows:
                r["collected_at"] = collected_at
            mismatched += sum(1 for r in rows if r.get("submitted_at") and r["submitted_at"][:10] != iso)
            if was_truncated:
                truncated.append(iso)
                log.warning("%s: hit --max-pages-per-day=%d, day may be incomplete", iso, args.max_pages_per_day)
            write_day(day, rows)
            m.add_file(day_path(day), rows=len(rows))
            fetched += 1
            n_rows += len(rows)
            if i % 30 == 0 or i == len(todo):
                log.info("progress %d/%d days | %d papers this run | %.0fs elapsed | last day %s",
                         i, len(todo), n_rows, time.time() - t0, iso)
            time.sleep(args.sleep)
    except KeyboardInterrupt:
        log.warning("interrupted -- every finished day is saved; re-run the same command to continue")
    finally:
        (OUT / "_failures.json").write_text(json.dumps(failures, indent=2))
        cov = coverage(args.start, args.end)
        m.metrics = {"days_fetched": fetched, "papers_fetched": n_rows, "failed_days": sorted(failures),
                     "truncated_days": truncated, "submitted_date_mismatches": mismatched,
                     "elapsed_s": round(time.time() - t0, 1), "coverage_after_run": cov}
        (OUT / "_runs").mkdir(exist_ok=True)
        (OUT / "_runs" / f"{run_id}.json").write_text(json.dumps(asdict(m), indent=2, default=str))
        log.info("done: %d days fetched, %d papers, %d failed. coverage: %d/%d days, %d papers total",
                 fetched, n_rows, len(failures), cov["days_done"], cov["days_in_range"], cov["papers"])
        if cov["empty_weekdays"]:
            log.info("empty weekdays (check these): %s", ", ".join(cov["empty_weekdays"][:20]))
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
