"""arXiv: new AI/ML papers via the official arXiv API (Atom feed, free, no key). IMPLEMENTED.

What is collected (configs/pipeline.yaml -> ingestion.arxiv)
------------------------------------------------------------
Every paper whose categories include one of `categories` (cs.AI, cs.LG; cross-lists count), by the UTC day
of its FIRST version (arXiv `submittedDate` = the record's `published`). Metadata only, no PDFs. The rules
are the same as in scripts/arxiv/download_arxiv_history.py, so the history and the nightly data match.

WHEN: the same lagged window as Hacker News.
  * History 2023-09-01 .. 2026-09-01 is imported ONCE from the CSV made by the history script
    (`just import-arxiv`, see ingestion/import_arxiv_history.py). The import also marks those days done in
    data/state/arxiv_days.json.
  * Every nightly run (cron, `just schedule`) collects the days from `start_date` up to
    `window_end_days_ago` (30) days ago that are not done yet: normally the one day that has just turned
    30 days old; the first run after the import catches up the gap since the end of the history.
  * Empty state (history not imported): a warning and nothing is collected, so a nightly run never starts
    a multi-hour backfill by accident. `max_days_per_run` caps a catch-up.

HOW: one API query per day, paged (`page_size`), at most one request every `delay_seconds` (arXiv asks for
>= 3 s), retries with backoff on HTTP 429 / 5xx and network errors. A day is marked done only after all its
pages arrived and the counts agree; a failing day stops this run and is retried the next night.

Record (one per paper) - preprocessing.normalize_arxiv():
    id                str        arXiv id without version, e.g. "2510.01234"
    title             str
    abstract          str
    authors           list[str]
    categories        list[str]  e.g. ["cs.LG", "cs.CL"]
    primary_category  str        e.g. "cs.LG"
    published         str        ISO 8601, first version, e.g. "2026-10-10T17:59:01Z"
    updated           str        ISO 8601, latest version (as of collection)
    url               str        https://arxiv.org/abs/<id>
    pdf_url           str        https://arxiv.org/pdf/<id>

arXiv papers are a trend signal only (papers per topic per day). They are NOT part of the RAG knowledge base.
"""

from __future__ import annotations

import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Iterable
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from rp_common import DATA_ROOT, get_logger

log = get_logger("ingestion.arxiv")

API_URL = "https://export.arxiv.org/api/query"
DEFAULT_CATEGORIES = ("cs.AI", "cs.LG")
NS = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom",
      "o": "http://a9.com/-/spec/opensearch/1.1/"}
MAX_PER_QUERY = 30000  # the arXiv API cannot page past this


# --------------------------------------------------------------------------- state
def state_path(root: Path | None = None) -> Path:
    return (root or DATA_ROOT) / "state" / "arxiv_days.json"


def load_done(root: Path | None = None) -> set[str]:
    p = state_path(root)
    return set(json.loads(p.read_text())) if p.exists() else set()


def mark_done(days: Iterable[str], root: Path | None = None) -> None:
    p = state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(load_done(root) | set(days)), indent=0))


# --------------------------------------------------------------------------- pure helpers (unit-tested)
def day_range(start: date, end: date) -> list[date]:
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def target_days(start: date, last: date, done: set[str]) -> list[date]:
    """Days in [start, last] that have not been collected yet, oldest first."""
    return [d for d in day_range(start, last) if d.isoformat() not in done]


def make_record(arxiv_id: str, title: str, abstract: str, authors: list[str], categories: list[str],
                primary_category: str, published: str, updated: str) -> dict:
    return {
        "id": arxiv_id, "title": title, "abstract": abstract, "authors": list(authors),
        "categories": list(categories), "primary_category": primary_category,
        "published": published, "updated": updated,
        "url": f"https://arxiv.org/abs/{arxiv_id}", "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
    }


def record_from_history_row(row: dict) -> dict:
    """One row of the history CSV (scripts/arxiv/download_arxiv_history.py) -> collector record."""
    return make_record(row["arxiv_id"], row["title"], row["abstract"], json.loads(row["authors_json"]),
                       json.loads(row["categories_json"]), row["primary_category"], row["published"],
                       row["updated"])


def query_for(day: date, categories: Iterable[str]) -> str:
    cats = " OR ".join(f"cat:{c}" for c in categories)
    return f"({cats}) AND submittedDate:[{day:%Y%m%d}0000 TO {day:%Y%m%d}2359]"


def parse_feed(data: bytes, day: date, categories: Iterable[str]) -> tuple[int, int, list[dict]]:
    """One API page -> (totalResults, startIndex, records). Raises on anything unexpected."""
    categories = set(categories)
    root = ET.fromstring(data)
    if root.tag != "{%s}feed" % NS["a"]:
        raise ValueError("expected an arXiv Atom feed")
    entries = root.findall("a:entry", NS)
    for e in entries:
        if "/api/errors" in e.findtext("a:id", "", NS):
            raise ValueError(e.findtext("a:summary", "arXiv API error", NS))
    total = int(root.findtext("o:totalResults", namespaces=NS))
    offset = int(root.findtext("o:startIndex", namespaces=NS))
    records = []
    for e in entries:
        def text(tag: str, e=e) -> str:
            return " ".join(e.findtext(tag, "", NS).split())

        url = text("a:id")
        arxiv_id = re.sub(r"v\d+$", "", url.split("/abs/", 1)[-1])
        published = text("a:published")
        cats = [c.attrib["term"] for c in e.findall("a:category", NS)]
        if "/abs/" not in url or not arxiv_id or not text("a:title"):
            raise ValueError("paper without a valid id or title")
        if date.fromisoformat(published[:10]) != day:
            raise ValueError(f"paper {arxiv_id} was first submitted on {published[:10]}, not on {day}")
        if not categories.intersection(cats):
            raise ValueError(f"paper {arxiv_id} has none of the categories {sorted(categories)}")
        primary = e.find("x:primary_category", NS)
        records.append(make_record(
            arxiv_id, text("a:title"), text("a:summary"),
            [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)],
            cats, primary.get("term", "") if primary is not None else "", published, text("a:updated")))
    return total, offset, records


# --------------------------------------------------------------------------- API
class Client:
    """arXiv API client: one request at a time, >= `delay` seconds apart, retries on 429 / 5xx / network."""

    def __init__(self, delay: float = 5.0, timeout: float = 120, retries: int = 3):
        self.delay = max(3.2, float(delay))
        self.timeout = float(timeout)
        self.retries = int(retries)
        self.last_request = 0.0
        self.requests = 0

    def fetch(self, query: str, offset: int, page_size: int) -> bytes:
        params = urlencode(dict(search_query=query, start=offset, max_results=page_size,
                                sortBy="submittedDate", sortOrder="ascending"))
        request = Request(f"{API_URL}?{params}", headers={"User-Agent": "ResearchPulse-arXiv-collector/1.0"})
        for attempt in range(self.retries + 1):
            time.sleep(max(0.0, self.delay - (time.monotonic() - self.last_request)))
            self.last_request = time.monotonic()
            self.requests += 1
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    return response.read()
            except HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == self.retries:
                    raise
                reason = f"HTTP {exc.code}"
                retry = exc.headers.get("Retry-After", "") if exc.headers else ""
                try:
                    wait = float(retry) if retry.isdigit() else max(
                        0.0, (parsedate_to_datetime(retry) - datetime.now(timezone.utc)).total_seconds())
                except (ValueError, TypeError, OverflowError):
                    wait = 0.0
                pause = max((60 if exc.code == 429 else 15) * 2 ** attempt, wait)
            except (URLError, TimeoutError, ConnectionError) as exc:
                if attempt == self.retries:
                    raise
                reason = f"{type(exc).__name__}: {exc}"
                pause = 15 * 2 ** attempt
            log.warning("arXiv %s; retry %d/%d in %.0fs", reason, attempt + 1, self.retries, pause)
            time.sleep(pause)
        raise RuntimeError("unreachable")


def fetch_day(client, day: date, categories: Iterable[str], page_size: int = 100) -> list[dict]:
    """Every paper first submitted on `day` (UTC), all pages, with consistency checks."""
    categories = tuple(categories)
    offset, expected, papers = 0, None, {}
    while expected is None or offset < expected:
        total, got_offset, records = parse_feed(client.fetch(query_for(day, categories), offset, page_size),
                                                day, categories)
        if total > MAX_PER_QUERY:
            raise ValueError(f"{total} results for one day: more than the API can page through")
        if expected is not None and total != expected:
            raise ValueError("result count changed while paging")
        if got_offset != offset or len(records) > page_size or offset + len(records) > total:
            raise ValueError("unexpected pagination")
        if not records and offset < total:
            raise ValueError("empty page before the last result")
        for r in records:
            if r["id"] in papers:
                raise ValueError(f"duplicate result {r['id']}")
            papers[r["id"]] = r
        offset += len(records)
        expected = total
        if total == 0:
            break
    if len(papers) != expected:
        raise ValueError(f"got {len(papers)} papers, the API reported {expected}")
    return sorted(papers.values(), key=lambda r: (r["published"], r["id"]))


def collect(cfg: dict, client=None, today: date | None = None, root: Path | None = None) -> Iterable[dict]:
    categories = tuple(cfg.get("categories") or DEFAULT_CATEGORIES)
    start = date.fromisoformat(str(cfg.get("start_date", "2023-09-01")))
    today = today or datetime.now(timezone.utc).date()
    last = today - timedelta(days=int(cfg.get("window_end_days_ago", 30)))
    done = load_done(root)
    if not done:
        log.warning("arXiv: %s is empty -> import the history first (`just import-arxiv`). Nothing collected, "
                    "so that a nightly run does not start a multi-hour backfill.", state_path(root))
        return
    days = target_days(start, last, done)
    if not days:
        log.info("arXiv: every day up to %s is already collected -> nothing to do", last)
        return
    cap = int(cfg.get("max_days_per_run", 60))
    if len(days) > cap:
        log.warning("arXiv: %d days missing, collecting the oldest %d this run (max_days_per_run)", len(days), cap)
        days = days[:cap]
    client = client or Client(cfg.get("delay_seconds", 5.0), cfg.get("timeout_seconds", 120), cfg.get("retries", 3))
    page_size = int(cfg.get("page_size", 100))
    log.info("arXiv: collecting %d day(s) %s .. %s, categories %s", len(days), days[0], days[-1], list(categories))
    for day in days:
        try:
            records = fetch_day(client, day, categories, page_size)
        except Exception as e:  # noqa: BLE001 - stop politely, keep what is done, retry the day next run
            log.error("arXiv %s failed (%s: %s) -> not marked done; stopping this run, retried next run",
                      day, type(e).__name__, e)
            break
        yield from records
        mark_done([day.isoformat()], root)
        log.info("arXiv %s: %d papers", day, len(records))
