#!/usr/bin/env python3
"""Add Semantic Scholar citation COUNTS to an arXiv CSV. Python 3.9+, stdlib only.

Set S2_API_KEY in your terminal, then:
    python3 enrich_arxiv_citations.py --limit 100   # test 100 NEW papers
    python3 enrich_arxiv_citations.py               # finish the rest

Uses arxiv_id directly with POST /graph/v1/paper/batch (500 IDs/request).
Waits at least 1 second before each request; 429 backoff waits are additional.
Adapted from the batch/retry approach in Vica1106/ac215-trend-detector's
enrich_paper_popularity_fast.py; no conference/Hugging Face dependencies.

One new *_with_citations.csv is kept; the original CSV is unchanged. The output
contains CHECKED rows only, in input order. Rerun with the same original input
and same output to resume; the first --limit 100 run and the full run share it.
For a resume mismatch, --diagnose reports the first differing row/column without
API calls or file writes. --resume-by-id instead checks all saved IDs against
the input and skips them by ID. This tolerates reordered rows or changed source
metadata while preserving existing output rows and their metadata as saved.
In this mode the output retains existing order and appends missing input IDs;
continue to use --resume-by-id on subsequent runs. Both inputs must still have
the same columns. Saved duplicates, unknown IDs and malformed rows are rejected.
Matched and unmatched rows are both checkpoints. Missing matches/metrics are
blank, not zero. The CSV itself is the checkpoint; no cache or log files.
Streaming batches avoid keeping all abstracts in RAM or rewriting the entire
CSV every batch. Each batch is flushed/fsynced. A handled interruption during
writing rolls the current batch back; malformed existing CSVs are rejected.
Do not change the input while a run is active or run simultaneous writers.

Counts reflect the retrieval date, not historical citation counts. References
is a count, not the list of referenced papers. No title-search fallback. To
refresh counts or retry unmatched papers later, use a NEW --output filename.
API docs: https://api.semanticscholar.org/api-docs/
"""

import argparse
import csv
import io
import json
import logging
import math
import os
import re
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from itertools import islice
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


LOG = logging.getLogger("arxiv_citations")
METRICS = {"Citations": "citationCount",
           "Influential_Citations": "influentialCitationCount",
           "References": "referenceCount"}
EXTRA = (*METRICS, "S2_Paper_ID", "Citation_Status", "Metrics_Retrieved_At")
API_FIELDS = "paperId,externalIds,citationCount,influentialCitationCount,referenceCount"
BATCH_URL = "https://api.semanticscholar.org/graph/v1/paper/batch?" + urlencode({"fields": API_FIELDS})
DEFAULT_INPUT = "arxiv_ai_lg_2023-09-01_2026-09-01.csv"


def normalize_id(value):
    value = re.sub(r"^(?:https?://arxiv\.org/abs/|arxiv:)", "", value.strip(), flags=re.I)
    value = re.sub(r"v\d+$", "", value)
    if not re.fullmatch(r"(?:\d{4}\.\d{4,5}|[A-Za-z.-]+/\d{7})", value):
        raise ValueError(f"Invalid arxiv_id: {value!r}")
    return value


def valid_source(row, fields):
    if None in row or any(row.get(f) is None for f in fields):
        raise ValueError("Input contains an incomplete CSV row")
    return normalize_id(row["arxiv_id"])


def inspect_input(path):
    ids = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if "arxiv_id" not in fields or len(fields) != len(set(fields)):
            raise ValueError("Input must have unique column names including arxiv_id")
        if set(fields).intersection(EXTRA):
            raise ValueError("Use the ORIGINAL arXiv CSV as --input, not an enriched output")
        for row in reader:
            paper_id = valid_source(row, fields)
            if paper_id in ids:
                raise ValueError(f"Duplicate arxiv_id in input: {paper_id}")
            ids.add(paper_id)
    return fields, ids


def resume(output, source, fields, input_ids, by_id=False):
    """Validate saved data. Strict mode consumes the matching input prefix."""
    counts = Counter()
    saved_ids = set()
    if not output.exists() or output.stat().st_size == 0:
        return counts, saved_ids
    with output.open("rb") as raw:
        raw.seek(-1, 2)
        if raw.read(1) != b"\n":
            raise ValueError("Existing output ends mid-write; repair/restore its last row before resuming")
    with output.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames != fields + list(EXTRA):
            raise ValueError("Existing output has different columns; choose a NEW --output")
        for row_number, saved in enumerate(reader, 1):
            if None in saved or any(saved.get(f) is None for f in reader.fieldnames):
                raise ValueError("Existing output has an incomplete row; restore it before resuming")
            paper_id = normalize_id(saved["arxiv_id"])
            if paper_id in saved_ids:
                raise ValueError(f"Duplicate saved arxiv_id at output data row {row_number}: {paper_id}")
            if paper_id not in input_ids:
                raise ValueError(f"Saved arxiv_id not found in input at output data row {row_number}: {paper_id}. Check --input/--output paths.")
            if not by_id:
                original = next(source, None)
                if original is None:
                    raise ValueError(f"Output has more rows than input (output data row {row_number})")
                differences = [f for f in fields if original.get(f) != saved[f]]
                if differences:
                    field = differences[0]
                    raise ValueError(
                        f"Resume mismatch at data row {row_number}; "
                        f"input ID={original.get('arxiv_id')!r}, output ID={saved['arxiv_id']!r}; "
                        f"different columns={differences}; first difference {field}: "
                        f"input={str(original.get(field))[:120]!r}, output={saved[field][:120]!r}. "
                        "Use --diagnose to inspect; --resume-by-id can continue after checking saved IDs."
                    )
            status = saved["Citation_Status"]
            if status not in {"matched", "matched_partial", "unmatched", "id_mismatch"}:
                raise ValueError("Existing output has an invalid Citation_Status")
            for name in METRICS:
                if saved[name] and not saved[name].isdigit():
                    raise ValueError("Existing output has an invalid citation count")
            if status == "matched" and (not saved["S2_Paper_ID"] or
                                         any(saved[f] == "" for f in METRICS)):
                raise ValueError("Existing matched row lacks metrics or S2_Paper_ID")
            if not saved["Metrics_Retrieved_At"]:
                raise ValueError("Existing output lacks retrieval timestamps")
            if datetime.fromisoformat(saved["Metrics_Retrieved_At"]).tzinfo is None:
                raise ValueError("Existing output has an invalid retrieval timestamp")
            counts[status] += 1
            saved_ids.add(paper_id)
    return counts, saved_ids


def retry_after(headers):
    value = headers.get("Retry-After", "")
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return 0.0


def post_batch(ids, key, delay=1.0, timeout=60, retries=3):
    request = Request(BATCH_URL, method="POST",
                      data=json.dumps({"ids": ["ARXIV:" + pid for pid in ids]}).encode(),
                      headers={"Accept": "application/json", "Content-Type": "application/json",
                               "User-Agent": "ResearchPulse-arxiv-citations/1.0", "x-api-key": key})
    for attempt in range(retries + 1):
        time.sleep(delay)
        try:
            with urlopen(request, timeout=timeout) as response:
                results = json.load(response)
            if not isinstance(results, list) or len(results) != len(ids):
                raise ValueError("Batch response length differs from request; nothing saved for this batch")
            if any(item is not None and not isinstance(item, dict) for item in results):
                raise ValueError("Unexpected batch response item; nothing saved for this batch")
            return results
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == retries:
                raise
            wait = max((60 if exc.code == 429 else 5) * 2 ** attempt, retry_after(exc.headers))
            LOG.warning("HTTP %s | retry %s/%s in %.1fs", exc.code, attempt + 1, retries, wait)
        except (URLError, TimeoutError, ConnectionError) as exc:
            if attempt == retries:
                raise
            wait = 5 * 2 ** attempt
            LOG.warning("%s | retry %s/%s in %.1fs", exc, attempt + 1, retries, wait)
        time.sleep(wait)


def enrich(row, paper_id, match, retrieved):
    result = dict(row, **{f: "" for f in EXTRA})
    result["Metrics_Retrieved_At"] = retrieved
    result["Citation_Status"] = "unmatched"
    if match is None:
        return result
    if not isinstance(match.get("paperId"), str) or not match["paperId"]:
        raise ValueError(f"S2 response lacks paperId for {paper_id}")
    result["S2_Paper_ID"] = match["paperId"]
    found_id = (match.get("externalIds") or {}).get("ArXiv")
    if found_id and normalize_id(found_id) != paper_id:
        result["Citation_Status"] = "id_mismatch"
        return result
    for name, field in METRICS.items():
        value = match.get(field)
        if value is not None:
            if type(value) is not int or value < 0:
                raise ValueError(f"Invalid {field} for {paper_id}: {value!r}")
            result[name] = value
    result["Citation_Status"] = "matched_partial" if any(result[f] == "" for f in METRICS) else "matched"
    return result


def append_batch(path, rows, fields):
    """Build a batch before touching disk; rollback on handled write failure."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=fields)
    if not path.exists() or path.stat().st_size == 0:
        writer.writeheader()
    writer.writerows(rows)
    content = buffer.getvalue().encode("utf-8")
    with path.open("r+b" if path.exists() else "w+b") as handle:
        handle.seek(0, 2)
        offset = handle.tell()
        try:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        except BaseException:
            handle.seek(offset)
            handle.truncate()
            handle.flush()
            raise


def run(args, key):
    started = time.monotonic()
    LOG.info("Input file: %s", args.input.resolve())
    LOG.info("Output file: %s", args.output.resolve())
    fields, input_ids = inspect_input(args.input)
    total = len(input_ids)
    counts = Counter()
    new = 0
    with args.input.open(encoding="utf-8-sig", newline="") as handle:
        source = csv.DictReader(handle, strict=True)
        counts, saved_ids = resume(args.output, source, fields, input_ids, args.resume_by_id)
        existing = sum(counts.values())
        if args.diagnose:
            LOG.info("Validation passed | %s saved IDs | %s input IDs | mode: %s. No API requests or file writes.",
                     f"{existing:,}", f"{total:,}", "by ID" if args.resume_by_id else "strict")
            return
        if args.resume_by_id:
            LOG.info("Resume by arxiv_id: keeping saved rows; only missing IDs will be requested.")
            source = (row for row in source if normalize_id(row["arxiv_id"]) not in saved_ids)
        LOG.info("Input %s papers | already checked %s | batch size %s | request delay %.1fs",
                 f"{total:,}", f"{existing:,}", args.batch_size, args.delay)
        try:
            while not args.limit or new < args.limit:
                size = min(args.batch_size, args.limit - new) if args.limit else args.batch_size
                batch = list(islice(source, size))
                if not batch:
                    break
                ids = [valid_source(row, fields) for row in batch]
                matches = post_batch(ids, key, args.delay, args.timeout, args.retries)
                retrieved = datetime.now(timezone.utc).isoformat(timespec="seconds")
                enriched = [enrich(row, pid, match, retrieved)
                            for row, pid, match in zip(batch, ids, matches)]
                append_batch(args.output, enriched, fields + list(EXTRA))
                counts.update(row["Citation_Status"] for row in enriched)
                saved_ids.update(ids)
                new += len(batch)
                LOG.info("Saved %s/%s | matched %s | partial %s | unmatched %s | ID mismatch %s | %.2f min",
                         f"{sum(counts.values()):,}", f"{total:,}", f"{counts['matched']:,}",
                         f"{counts['matched_partial']:,}", f"{counts['unmatched']:,}",
                         f"{counts['id_mismatch']:,}", (time.monotonic() - started) / 60)
            if total == 0 and not args.output.exists():
                append_batch(args.output, [], fields + list(EXTRA))
        finally:
            LOG.info("Output: %s | checked %s/%s | new this run %s | this run %.2f min",
                     args.output, f"{sum(counts.values()):,}", f"{total:,}", f"{new:,}",
                     (time.monotonic() - started) / 60)
    if sum(counts.values()) == total:
        LOG.info("Complete: all input rows checked (unmatched rows may remain).")
    else:
        LOG.info("Run limit reached. Run again without --limit to continue.")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=Path(DEFAULT_INPUT))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, default=0, help="NEW papers this run; 0 = all")
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds before every request; minimum 1.0")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--diagnose", action="store_true", help="Validate CSVs and report differences; no API key, network or writes")
    parser.add_argument("--resume-by-id", action="store_true", help="Skip saved arxiv_ids even if input order/source metadata changed; preserve saved rows")
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 500 or args.limit < 0 or not 0 <= args.retries <= 8:
        parser.error("Require batch-size 1..500, limit >= 0 and retries 0..8")
    if not math.isfinite(args.delay) or not math.isfinite(args.timeout) or args.delay < 1.0 or args.timeout <= 0:
        parser.error("Require finite delay >= 1.0 and timeout > 0")
    args.output = args.output or args.input.with_name(args.input.stem + "_with_citations.csv")
    if args.output.resolve() == args.input.resolve():
        parser.error("--output must differ from --input")
    key = os.environ.get("S2_API_KEY", "").strip()
    if not key and not args.diagnose:
        parser.error("Set S2_API_KEY to your Semantic Scholar API key in this terminal first")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    if not args.diagnose:
        args.output.parent.mkdir(parents=True, exist_ok=True)
    try:
        run(args, key)
    except KeyboardInterrupt:
        LOG.warning("Stopped. Rerun with the same input/output to resume.")
        return 130
    except Exception as exc:
        LOG.error("Incomplete: %s", exc)
        LOG.info("Previously saved batches remain. Check the reported paths and mismatch details before resuming.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
