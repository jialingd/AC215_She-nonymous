"""One-off import of the arXiv history CSV into the pipeline (no API calls).

    just import-arxiv          # runs the two steps below in the containers
    docker compose run --rm --no-deps ingestion python -m ingestion.import_arxiv_history
    docker compose run --rm --no-deps -e SNAPSHOT_ID=$(cat data/raw/LATEST) preprocessing

Input : $DATA_ROOT/external/arxiv/history_v1/arxiv_ai_lg_2023-09-01_2026-09-01_with_citations.csv (pulled from
        DATA_BUCKET when it is not local), made by scripts/arxiv/download_arxiv_history.py +
        enrich_arxiv_citations.py. The plain CSV without citations works too.
        The Semantic Scholar citation columns are NOT imported: citation counts are as of 2026-10, so they
        would leak the future into the backtest. They stay in the archived CSV for after-the-fact evaluation.
Output: raw/<sid>/arxiv.jsonl in the same record format as the nightly collector (ingestion/sources/arxiv.py)
        + manifest.json (CSV path, SHA-256, rows, date range), raw/LATEST -> <sid>, and
        state/arxiv_days.json with every day from --start to --end marked done, so the nightly collector only
        fetches the days after the history.

The whole CSV is validated first (columns, unique ids, first-submission dates inside --start..--end,
categories); nothing is written if that fails. The import refuses to run when state/arxiv_days.json already
has days (history imported before) unless --force.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

from rp_common import remote
from rp_common import (
    DATA_ROOT,
    Manifest,
    file_sha256,
    get_logger,
    load_config,
    new_snapshot_id,
    set_latest,
    stage_dir,
    write_manifest,
)

from ingestion.sources.arxiv import DEFAULT_CATEGORIES, day_range, load_done, mark_done, record_from_history_row

log = get_logger("import_arxiv")

DEFAULT_CSV = "external/arxiv/history_v1/arxiv_ai_lg_2023-09-01_2026-09-01_with_citations.csv"
# the columns the importer uses; any other column (e.g. the citation columns) is ignored
FIELDS = ("arxiv_id", "title", "abstract", "authors_json", "published", "updated",
          "primary_category", "categories_json", "retrieved_at")


def ignored_columns(path: Path) -> list[str]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        header = next(csv.reader(f), [])
    return [c for c in header if c not in FIELDS]


def _rows(path: Path):
    csv.field_size_limit(sys.maxsize)  # some papers list hundreds of authors
    with open(path, encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        missing = [c for c in FIELDS if c not in (reader.fieldnames or ())]
        if missing:
            raise ValueError(f"{path.name}: missing columns {missing} (got {reader.fieldnames})")
        for row in reader:
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"{path.name}: incomplete row near line {reader.line_num}")
            yield row


def validate(path: Path, start: date, end: date, categories) -> dict:
    """Check the whole file before anything is written. Returns row count and date range."""
    categories, ids, days = set(categories), set(), []
    for row in _rows(path):
        pid = row["arxiv_id"]
        if not pid or pid in ids:
            raise ValueError(f"missing or duplicate arxiv_id {pid!r}")
        d = date.fromisoformat(row["published"][:10])
        if not start <= d <= end:
            raise ValueError(f"{pid} was first submitted on {d}, outside {start} .. {end}")
        if not categories.intersection(json.loads(row["categories_json"])):
            raise ValueError(f"{pid} has none of the categories {sorted(categories)}")
        ids.add(pid)
        days.append(d)
    return {"rows": len(ids), "first_published": str(min(days)) if days else None,
            "last_published": str(max(days)) if days else None}


def import_history(csv_path: Path, start: date, end: date, categories, root: Path | None = None,
                   force: bool = False, csv_name: str | None = None) -> str:
    """Write the raw snapshot + manifest + state. Returns the new snapshot id."""
    if load_done(root) and not force:
        raise SystemExit("state/arxiv_days.json already lists collected days: the history was imported before "
                         "(use --force to import it again)")
    log.info("validating %s ...", csv_path)
    stats = validate(csv_path, start, end, categories)
    snapshot_id = new_snapshot_id()
    out = stage_dir("raw", snapshot_id, root) / "arxiv.jsonl"
    with open(out, "w") as f:
        for row in _rows(csv_path):
            f.write(json.dumps(record_from_history_row(row), ensure_ascii=False) + "\n")
    m = Manifest(snapshot_id=snapshot_id, stage="raw", params={
        "mode": "import",
        "sources": {"arxiv": "history_import"},
        "arxiv_history": {"csv": csv_name or csv_path.name, "csv_sha256": file_sha256(csv_path),
                          "start": str(start), "end": str(end), "categories": sorted(categories),
                          "ignored_columns": ignored_columns(csv_path), **stats},
    })
    m.add_file(out, rows=stats["rows"])
    m.metrics = {"arxiv.jsonl": stats["rows"]}
    write_manifest(m, root)
    set_latest("raw", snapshot_id, root)
    mark_done((d.isoformat() for d in day_range(start, end)), root)  # last: only after the snapshot exists
    log.info("raw snapshot %s: %d papers (%s .. %s); state marks %s .. %s done", snapshot_id, stats["rows"],
             stats["first_published"], stats["last_published"], start, end)
    return snapshot_id


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", default=DEFAULT_CSV, help=f"path relative to DATA_ROOT (and the bucket); default {DEFAULT_CSV}")
    p.add_argument("--start", type=date.fromisoformat, default=date(2023, 9, 1))
    p.add_argument("--end", type=date.fromisoformat, default=date(2026, 9, 1))
    p.add_argument("--force", action="store_true", help="import even if state/arxiv_days.json already has days")
    args = p.parse_args(argv)
    if args.start > args.end:
        p.error("--start must be on or before --end")
    cfg = load_config()["ingestion"].get("arxiv") or {}
    categories = tuple(cfg.get("categories") or DEFAULT_CATEGORIES)

    remote.pull("state")
    path = DATA_ROOT / args.csv
    if not path.exists():
        remote.pull(args.csv)
    if not path.exists():
        raise SystemExit(f"history CSV not found: {path} (put it there, or in the bucket at <DATA_BUCKET>/{args.csv})")
    snapshot_id = import_history(path, args.start, args.end, categories, force=args.force, csv_name=args.csv)
    remote.push(f"raw/{snapshot_id}", "raw/LATEST", "state")
    log.info("done. Next: preprocess it into the warehouse with SNAPSHOT_ID=%s (`just import-arxiv` does this)",
             snapshot_id)


if __name__ == "__main__":
    main()
