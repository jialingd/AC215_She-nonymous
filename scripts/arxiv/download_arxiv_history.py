#!/usr/bin/env python3
"""Download three years of arXiv AI/LG metadata into ONE CSV.

Run: python3 download_arxiv_history.py
Default UTC first-submission dates: 2023-09-01 through 2026-09-01 (inclusive).
Only cs.AI or cs.LG (including cross-lists), nine columns, no PDFs/API keys.
Uses the standard library only (Python 3.9+).

Only the CSV is kept. Counts and this-run timing are printed in the terminal.
Completed date batches are saved atomically. Re-run the SAME command to resume;
the last saved data batch is checked again and IDs are deduplicated.
An interrupted current batch is fetched again. Empty trailing batches are also
checked again on resume because there is no separate checkpoint file.
Use a fresh CSV when changing dates or when you want to refresh metadata.
Do not run two copies against the same output file.
A transient .tmp file is used during saving and removed after a normal stop.
The API returns current metadata, not historical versions as known at publication.
Conservative defaults: daily batches, 100 papers/page, 5-second request interval,
120-second timeout. HTTP 429 triggers waits of at least 60, 120, 240 seconds.
Server failures may still require stopping and trying again after recovery.
"""

import argparse
import csv
import json
import logging
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

CATEGORIES = ("cs.AI", "cs.LG")

FIELDS = ("arxiv_id", "title", "abstract", "authors_json", "published", "updated",
          "primary_category", "categories_json", "retrieved_at")

NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom",
      "o": "http://a9.com/-/spec/opensearch/1.1/"}

LOG = logging.getLogger("arxiv_ai_lg")

def now():
    return datetime.now(timezone.utc).isoformat()

def date_windows(start, end, chunk_days=1):
    """Small contiguous UTC date batches, clipped at the requested end date."""
    while start <= end:
        stop = min(start + timedelta(days=chunk_days - 1), end)
        yield start, stop
        start = stop + timedelta(days=1)

def query_for(start, end):
    cats = " OR ".join(f"cat:{c}" for c in CATEGORIES)
    return f"({cats}) AND submittedDate:[{start:%Y%m%d}0000 TO {end:%Y%m%d}2359]"

def parse_feed(data, start, end):
    root = ET.fromstring(data)
    if root.tag != "{" + NS["a"] + "}feed":
        raise ValueError("Expected an arXiv Atom feed")
    entries = root.findall("a:entry", NS)
    for entry in entries:
        if "/api/errors" in entry.findtext("a:id", "", NS):
            raise ValueError(entry.findtext("a:summary", "arXiv API error", NS))
    total = int(root.findtext("o:totalResults", namespaces=NS))
    offset = int(root.findtext("o:startIndex", namespaces=NS))
    rows = []
    for entry in entries:
        def text(tag):
            return " ".join(entry.findtext(tag, "", NS).split())

        url = text("a:id")
        paper_id = re.sub(r"v\d+$", "", url.split("/abs/", 1)[-1])
        published = text("a:published")
        cats = [c.attrib["term"] for c in entry.findall("a:category", NS)]
        if "/abs/" not in url or not paper_id or not text("a:title"):
            raise ValueError("Paper is missing a valid ID or title")
        if not start <= date.fromisoformat(published[:10]) <= end:
            raise ValueError("Paper falls outside requested submission dates")
        if not set(cats).intersection(CATEGORIES):
            raise ValueError("Paper has neither cs.AI nor cs.LG in its categories")
        primary = entry.find("x:primary_category", NS)
        rows.append(dict(
            arxiv_id=paper_id, title=text("a:title"), abstract=text("a:summary"),
            authors_json=json.dumps([a.findtext("a:name", "", NS)
                                     for a in entry.findall("a:author", NS)], ensure_ascii=False),
            published=published, updated=text("a:updated"),
            primary_category=primary.get("term", "") if primary is not None else "",
            categories_json=json.dumps(cats), retrieved_at=now(),
        ))
    return total, offset, rows

class Client:
    def __init__(self, delay=5.0, timeout=120, retries=3):
        self.last_request = 0.0
        self.requests = 0
        self.delay = max(3.2, delay)
        self.timeout = timeout
        self.retries = retries

    def fetch(self, query, offset, page_size):
        params = urlencode(dict(search_query=query, start=offset, max_results=page_size,
                                sortBy="submittedDate", sortOrder="ascending"))
        request = Request("https://export.arxiv.org/api/query?" + params,
                          headers={"User-Agent": "ResearchPulse-arXiv-AI-LG-collector/1.0"})
        for attempt in range(self.retries + 1):
            time.sleep(max(0, self.delay - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            self.requests += 1
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return response.read()
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
                reason = f"HTTP {exc.code}: {exc.reason}"
                retry = exc.headers.get("Retry-After", "")
                try:
                    wait = float(retry) if retry.isdigit() else max(
                        0, (parsedate_to_datetime(retry) - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    wait = 0
                delay = max((60 if exc.code == 429 else 15) * 2 ** attempt, wait)
            except (URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.retries:
                    raise
                reason = f"{type(exc).__name__}: {exc}"
                delay = 15 * 2 ** attempt
            LOG.warning("%s; retry %s/%s in %.1fs", reason, attempt + 1, self.retries, delay)
            time.sleep(delay)


def load_existing(path, start, end):
    """Keep only IDs and dates in memory; the CSV stores the document text."""
    saved = {}
    if not path.exists():
        return saved
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError("Existing CSV has different columns; use a new --output filename")
        latest = None
        for row in reader:
            if None in row or any(row.get(k) is None for k in FIELDS):
                raise ValueError("Existing CSV has an incomplete row; use a fresh output file")
            paper_id = row["arxiv_id"]
            published = date.fromisoformat(row["published"][:10])
            if not paper_id or paper_id in saved:
                raise ValueError("Existing CSV has missing or duplicate IDs")
            if not start <= published <= end:
                raise ValueError("Existing CSV has other dates; use a new --output filename")
            if not set(json.loads(row["categories_json"])).intersection(CATEGORIES):
                raise ValueError("Existing CSV has other categories; use a new --output filename")
            if latest is not None and published < latest:
                raise ValueError("Existing CSV is not in download order; use a new --output filename")
            latest = published
            saved[paper_id] = published
    return saved


def save_week(path, rows, already_exists):
    """Atomic append: a stop cannot leave a half-written CSV record."""
    if not rows and already_exists:
        return
    temp = path.with_name(path.name + ".tmp")
    try:
        with temp.open("wb") as dest:
            if already_exists:
                with path.open("rb") as source:
                    shutil.copyfileobj(source, dest)
        with temp.open("a", encoding="utf-8" if already_exists else "utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            if not already_exists:
                writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def download(start, end, page_size, output, client=None, chunk_days=1):
    clock = time.perf_counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    saved = load_existing(output, start, end)
    previous_count = len(saved)
    resume_day = max(saved.values()) if saved else start
    client = client or Client()
    LOG.info("UTC dates %s through %s | cs.AI OR cs.LG | existing papers: %s", start, end, len(saved))
    status = "incomplete"
    try:
        for a, b in date_windows(start, end, chunk_days):
            if b < resume_day:
                continue
            window_clock = time.perf_counter()
            offset, expected, week = 0, None, {}
            while expected is None or offset < expected:
                total, returned_offset, rows = parse_feed(client.fetch(query_for(a, b), offset, page_size), a, b)
                if total > 30000:
                    raise ValueError("Over 30,000 matches in one batch; use --chunk-days 1")
                if expected is not None and expected != total:
                    raise ValueError("API result count changed; re-run the same command to retry this batch")
                if returned_offset != offset or len(rows) > page_size or offset + len(rows) > total:
                    raise ValueError("Unexpected pagination; current batch has not been saved")
                if not rows and offset < total:
                    raise ValueError("Empty API page before completion; re-run to retry this batch")
                for row in rows:
                    if row["arxiv_id"] in week:
                        raise ValueError("Duplicate API result; re-run to retry this batch")
                    week[row["arxiv_id"]] = row
                offset += len(rows)
                expected = total
                LOG.info("%s to %s: %s/%s", a, b, offset, total)
                if total == 0:
                    break
            if len(week) != expected:
                raise ValueError("Batch count mismatch; current batch has not been saved")
            existing_week = {pid for pid, day in saved.items() if a <= day <= b}
            if not existing_week.issubset(week):
                raise ValueError("Saved batch differs from current API results; use a NEW output CSV")
            new_rows = sorted((r for pid, r in week.items() if pid not in saved),
                              key=lambda r: (r["published"], r["arxiv_id"]))
            # Preserve order if additional records appeared in a previously saved week.
            if new_rows and saved and date.fromisoformat(new_rows[0]["published"][:10]) < max(saved.values()):
                raise ValueError("An older record was added to a saved week; use a NEW output CSV")
            save_week(output, new_rows, output.exists())
            for row in new_rows:
                saved[row["arxiv_id"]] = date.fromisoformat(row["published"][:10])
            LOG.info("Batch saved: %s papers, %s new | total %s | %.1fs", expected,
                     len(new_rows), len(saved), time.perf_counter() - window_clock)
        if not output.exists():
            save_week(output, [], False)
        status = "complete"
    finally:
        LOG.info("Status: %s | total %s unique papers | new this run %s | this run %.2f min | requests %s",
                 status, len(saved), len(saved) - previous_count,
                 (time.perf_counter() - clock) / 60, client.requests)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=date.fromisoformat, default=date(2023, 9, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date(2026, 9, 1))
    parser.add_argument("--page-size", type=int, default=100)
    parser.add_argument("--chunk-days", type=int, default=1, help="Days per query (default: 1)")
    parser.add_argument("--delay", type=float, default=5.0, help="Minimum seconds between requests")
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3, help="Retries per request; 429 waits are at least 60/120/240 seconds")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.start > args.end:
        parser.error("--start must be on or before --end")
    if not 1 <= args.page_size <= 2000:
        parser.error("--page-size must be between 1 and 2000")
    if not 1 <= args.chunk_days <= 7:
        parser.error("--chunk-days must be between 1 and 7")
    if args.delay < 3.2 or args.timeout <= 0 or not 0 <= args.retries <= 10:
        parser.error("Require --delay >= 3.2, --timeout > 0 and --retries between 0 and 10")
    output = args.output or Path(f"arxiv_ai_lg_{args.start}_{args.end}.csv")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", stream=sys.stdout)
    try:
        download(args.start, args.end, args.page_size, output,
                 client=Client(args.delay, args.timeout, args.retries), chunk_days=args.chunk_days)
    except KeyboardInterrupt:
        LOG.warning("Stopped. Re-run the SAME command to resume from saved data, if any.")
        return 130
    except Exception as exc:
        LOG.error("Failed: %s", exc)
        if output.exists():
            LOG.info("Saved data remains in %s; re-run the SAME command to resume.", output)
        else:
            LOG.info("No CSV has been saved yet. No papers were downloaded successfully.")
        return 1
    LOG.info("Done. Output: %s", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

