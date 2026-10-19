"""Hugging Face Hub: new / trending models, datasets and daily papers.

Merged from the standalone `scripts/huggingface/{client,papers,artifacts}.py` dev scripts (commit
0649ebf on milestone2-template, field names verified against a live run on 2026-10-16) into
this collector. Stdlib only (urllib) -- no new dependency, no `just lock` needed.

Collects:
  - Daily Papers: the HF "papers of the day" feed (one request per day -> a clean daily time series),
    plus optional keyword search for long-tail papers the feed misses (`search_queries`).
  - Models / datasets created in the last `cfg["artifacts"]["window_days"]` days, per search
    term and per Hub tag (`search_queries` / `tags`), paged newest-first.
  - Spaces are intentionally NOT collected (decision 2026-10-17: mostly course homework /
    consumer apps, little text, few link to a paper -- see researchpulse-context.md).

Daily Papers WHEN: the same incremental, state-tracked catch-up as arxiv.py/hackernews.py (changed from a
fixed trailing `days_back`-day window on 2026-10-19 -- a nightly run was re-fetching the same 14 days every
time instead of advancing, so importing the history made it stall just past the end of the backfill).
  * History 2023-09-01 .. (the lag boundary at import time) is imported ONCE from the Daily Papers backfill
    (`just import-huggingface`, see ingestion/import_huggingface_history.py). The import also marks those
    days done in data/state/huggingface_days.json.
  * Every nightly run collects the days from `start_date` up to `window_end_days_ago` (30) days ago that are
    not done yet: normally the one day that has just turned 30 days old.
  * Empty state (history not imported): a warning and nothing is collected, so a nightly run never starts a
    multi-year backfill by accident.

HF_TOKEN (or HUGGINGFACE_TOKEN) in the environment is optional and only raises the rate limit;
every endpoint used here is public.

Record (one per model / dataset / paper) - preprocessing.normalize_huggingface():
    id            str   "<kind>:<repo id or arXiv id>", e.g. "model:org/name"
    kind          str   "model" | "dataset" | "paper"
    title         str   repo id or paper title
    text          str   short description / model-card summary / paper abstract
    author        str   organisation or user
    created_at    str   ISO 8601
    likes         int
    downloads     int   (0 for papers)
    tags          list[str]   e.g. pipeline tag, library, task
    url           str   https://huggingface.co/...
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Iterable

from rp_common import DATA_ROOT, get_logger

log = get_logger("ingestion")

USER_AGENT = "researchpulse/0.3 (AC215 course project; huggingface ingestion)"
BASE_URL = "https://huggingface.co"
_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*rel="?next"?')


class HfApiError(RuntimeError):
    pass


# --------------------------------------------------------------------------- stdlib HTTP client
def _headers() -> dict[str, str]:
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _build_url(path: str, params: dict[str, Any] | None = None) -> str:
    query = f"?{urllib.parse.urlencode(params, doseq=True)}" if params else ""
    return f"{BASE_URL}{path}{query}"


def _get_page(url: str, retries: int = 3, timeout: int = 30) -> tuple[Any, str | None]:
    """GET an absolute URL -> (parsed JSON, next-page URL or None).
    Retries on 429 / 5xx / transient network errors."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=_headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                m = _NEXT_RE.search(resp.headers.get("Link", "") or "")
                return json.loads(resp.read()), (m.group(1) if m else None)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(int(e.headers.get("Retry-After", 2 * (attempt + 1))))
                last_err = e
                continue
            if 500 <= e.code < 600:
                time.sleep(2 * (attempt + 1))
                last_err = e
                continue
            raise HfApiError(f"GET {url} -> HTTP {e.code}: {e.read()[:500]!r}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise HfApiError(f"GET {url} failed after {retries} attempts: {last_err}")


def _get_json(path: str, params: dict[str, Any] | None = None) -> Any:
    data, _ = _get_page(_build_url(path, params))
    return data


def _rows_from_response(data: Any, keys: tuple[str, ...]) -> list[dict]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for k in keys:
            if data.get(k):
                return data[k]
    return []


# --------------------------------------------------------------------------- daily papers
def _paper_row(item: dict[str, Any]) -> dict[str, Any]:
    paper = item.get("paper") if isinstance(item.get("paper"), dict) else item
    arxiv_id = paper.get("id") or item.get("id") or ""
    authors = paper.get("authors") or []
    author_names = [a.get("name") if isinstance(a, dict) else a for a in authors if a]
    org = (paper.get("organization") or item.get("organization") or {})
    author = ", ".join(n for n in author_names[:5] if n) or (org.get("name") if isinstance(org, dict) else None)
    return {
        "id": f"paper:{arxiv_id}" if arxiv_id else None,
        "kind": "paper",
        "title": paper.get("title") or item.get("title") or "",
        "text": paper.get("summary") or paper.get("ai_summary") or "",
        "author": author,
        # submitted_at = day the paper hit the HF feed (what the daily time series should count);
        # publishedAt is the arXiv date and can be weeks earlier (used as a fallback for search hits)
        "created_at": paper.get("submittedOnDailyAt") or paper.get("publishedAt") or item.get("publishedAt"),
        "likes": paper.get("upvotes", item.get("upvotes", 0)),
        "downloads": 0,
        "tags": paper.get("ai_keywords") or [],
        "url": f"https://huggingface.co/papers/{arxiv_id}" if arxiv_id else None,
    }


def _fetch_day_papers(date_str: str, page_size: int, max_pages: int) -> list[dict]:
    """Every Daily Papers row for one UTC day (YYYY-MM-DD), all pages."""
    rows, seen = [], set()
    for page in range(max_pages):
        items = _rows_from_response(
            _get_json("/api/daily_papers", {"date": date_str, "limit": page_size, "p": page}),
            ("papers", "dailyPapers"),
        )
        for item in items:
            row = _paper_row(item)
            if row["id"] and row["id"] not in seen:
                seen.add(row["id"])
                rows.append(row)
        if len(items) < page_size:
            break
    return rows


def _collect_daily_papers(cfg: dict, today: dt.date | None = None, root: Path | None = None) -> Iterable[dict]:
    """Same incremental, state-tracked catch-up as arxiv.collect() / hackernews.collect(): one
    /api/daily_papers request per day, for the days from `start_date` up to `window_end_days_ago` days ago
    that are not in state/huggingface_days.json yet. `just import-huggingface` marks the backfilled days
    done; a nightly run after that only fetches the day that has just turned `window_end_days_ago` days old.
    With an empty state (history not imported) nothing is collected, so a run never starts a multi-year
    backfill by accident."""
    page_size = min(int(cfg.get("page_size", 100)), 100)  # API max is 100
    max_pages_per_day = int(cfg.get("max_pages_per_day", 5))
    window_end_days_ago = int(cfg.get("window_end_days_ago", 30))
    start = dt.date.fromisoformat(str(cfg.get("start_date", "2023-09-01")))
    today = today or dt.datetime.now(dt.timezone.utc).date()
    last = today - dt.timedelta(days=window_end_days_ago)

    done = load_done(root)
    if not done:
        log.warning("huggingface: %s is empty -> import the history first (`just import-huggingface`). "
                    "Nothing collected, so a run does not start a multi-year backfill by accident.",
                    state_path(root))
    else:
        days = target_days(start, last, done)
        if not days:
            log.info("huggingface: every day up to %s is already collected -> nothing to do", last)
        else:
            cap = int(cfg.get("max_days_per_run", 60))
            if len(days) > cap:
                log.warning("huggingface: %d days missing, collecting the oldest %d this run "
                            "(max_days_per_run)", len(days), cap)
                days = days[:cap]
            log.info("huggingface: collecting daily papers for %d day(s) %s .. %s", len(days), days[0], days[-1])
            for day in days:
                date_str = day.isoformat()
                try:
                    rows = _fetch_day_papers(date_str, page_size, max_pages_per_day)
                except Exception as e:  # noqa: BLE001 - stop politely, keep what is done, retry next run
                    log.error("huggingface %s failed (%s: %s) -> not marked done; stopping this run, "
                             "retried next run", day, type(e).__name__, e)
                    break
                yield from rows
                mark_done([date_str], root)
                log.info("huggingface %s: %d papers", day, len(rows))

    # /api/papers/search has no date-range parameter -> apply the same lag by filtering created_at here.
    # Not state-tracked (no "day" to mark done): re-queried every run, duplicates settle via write_jsonl's
    # per-run id dedup and the warehouse's post_id dedup (keep="last").
    cutoff = _cutoff_iso(window_end_days_ago)
    seen: set[str] = set()
    for q in cfg.get("search_queries", []):
        data = _get_json("/api/papers/search", {"q": q[:250], "limit": cfg.get("search_limit", 50)})
        for item in _rows_from_response(data, ("papers",)):
            row = _paper_row(item)
            if row["id"] and row["id"] not in seen and row["created_at"] and row["created_at"] < cutoff:
                seen.add(row["id"])
                yield row


# --------------------------------------------------------------------------- artifacts (models, datasets)
_ENDPOINT = {"model": "/api/models", "dataset": "/api/datasets"}
_URL_PREFIX = {"model": "", "dataset": "datasets/"}


def _artifact_text(item: dict[str, Any]) -> str:
    card = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
    parts = [item.get("description"), item.get("shortDescription"), card.get("description")]
    seen, out = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            out.append(p.strip())
    return "\n".join(out)


def _artifact_row(kind: str, item: dict[str, Any]) -> dict[str, Any]:
    item = item or {}
    repo_id = item.get("id") or item.get("modelId") or ""
    author = item.get("author") or (repo_id.split("/")[0] if "/" in repo_id else None)
    tags = list(item.get("tags") or [])
    pipeline_tag = item.get("pipeline_tag")
    if pipeline_tag and pipeline_tag not in tags:
        tags.append(pipeline_tag)
    return {
        "id": f"{kind}:{repo_id}" if repo_id else None,
        "kind": kind,
        "title": repo_id,
        "text": _artifact_text(item),
        "author": author,
        "created_at": item.get("createdAt"),
        "likes": item.get("likes", 0),
        "downloads": item.get("downloads", 0),
        "tags": tags,
        "url": f"https://huggingface.co/{_URL_PREFIX[kind]}{repo_id}" if repo_id else None,
    }


def _cutoff_iso(window_days: float) -> str:
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=window_days)
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _paged_newest(kind: str, params: dict, cfg: dict) -> Iterable[dict]:
    """Page an /api/<kind>s query (newest-first) until an item is older than window_days."""
    cutoff = _cutoff_iso(cfg.get("window_days", 2))
    max_pages = int(cfg.get("max_pages_per_query", 10))
    url: str | None = _build_url(_ENDPOINT[kind], params)
    pages = 0
    while url:
        data, next_url = _get_page(url)
        pages += 1
        items = _rows_from_response(data, (f"{kind}s", "items"))
        reached_end = False
        for item in items:
            created = item.get("createdAt")
            if created and created < cutoff:
                reached_end = True
                break
            yield item
        if reached_end or not next_url:
            return
        if pages >= max_pages:
            log.warning(
                "huggingface %s query %r hit max_pages_per_query=%d before the %s-day window ended "
                "(count is a lower bound)", kind, params.get("search") or params.get("filter"),
                max_pages, cfg.get("window_days", 2),
            )
            return
        url = next_url


def _collect_artifacts(kind: str, cfg: dict) -> Iterable[dict]:
    """Artifacts of this kind created within the last window_days, per search term and per Hub tag."""
    base = {"sort": "createdAt", "direction": -1, "limit": int(cfg.get("per_query_limit", 100))}
    seen: set[str] = set()
    for q in cfg.get("search_queries", []):
        for item in _paged_newest(kind, {**base, "search": q}, cfg):
            row = _artifact_row(kind, item)
            if row["id"] and row["id"] not in seen:
                seen.add(row["id"])
                yield row
    for tag in cfg.get("tags", []):
        for item in _paged_newest(kind, {**base, "filter": tag}, cfg):
            row = _artifact_row(kind, item)
            if row["id"] and row["id"] not in seen:
                seen.add(row["id"])
                yield row


# --------------------------------------------------------------------------- history import / day state
# One-off backfill (ingestion/import_huggingface_history.py) reads scripts/huggingface/backfill.py's
# day=YYYY-MM-DD.jsonl dump and marks every imported day done here; _collect_daily_papers() above consults
# it the same way arxiv.py/hackernews.py do, for the same incremental catch-up.
def state_path(root: Path | None = None) -> Path:
    return (root or DATA_ROOT) / "state" / "huggingface_days.json"


def load_done(root: Path | None = None) -> set[str]:
    p = state_path(root)
    return set(json.loads(p.read_text())) if p.exists() else set()


def mark_done(days: Iterable[str], root: Path | None = None) -> None:
    p = state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(load_done(root) | set(days)), indent=0))


def day_range(start: dt.date, end: dt.date) -> list[dt.date]:
    return [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]


def target_days(start: dt.date, last: dt.date, done: set[str]) -> list[dt.date]:
    """Days in [start, last] that have not been collected yet, oldest first."""
    return [d for d in day_range(start, last) if d.isoformat() not in done]


def record_from_backfill_row(row: dict[str, Any]) -> dict[str, Any]:
    """One row of scripts/huggingface/backfill.py's day=YYYY-MM-DD.jsonl dump -> collector record.

    Same record shape as _paper_row() above (preprocessing.normalize_huggingface() does not care which
    produced it), built from the backfill's snake_case field names instead of a live /api/daily_papers
    response (e.g. submitted_at vs submittedOnDailyAt)."""
    arxiv_id = row.get("arxiv_id") or row.get("id") or ""
    authors = row.get("authors") or []
    author = ", ".join(a for a in authors[:5] if a) or (row.get("organization") or None)
    return {
        "id": f"paper:{arxiv_id}" if arxiv_id else None,
        "kind": "paper",
        "title": row.get("title") or "",
        "text": row.get("summary") or "",
        "author": author,
        "created_at": row.get("submitted_at") or row.get("published_at"),
        "likes": row.get("upvotes", 0),
        "downloads": 0,
        "tags": row.get("ai_keywords") or [],
        "url": row.get("url") or (f"https://huggingface.co/papers/{arxiv_id}" if arxiv_id else None),
    }


# --------------------------------------------------------------------------- entry point
def collect(cfg: dict, today: dt.date | None = None, root: Path | None = None) -> Iterable[dict]:
    kinds = cfg.get("kinds") or ["paper", "model", "dataset"]
    if "paper" in kinds:
        papers_cfg = cfg.get("daily_papers") or {}
        yield from _collect_daily_papers(papers_cfg, today=today, root=root)
    artifacts_cfg = cfg.get("artifacts") or {}
    for kind in ("model", "dataset"):
        if kind in kinds:
            log.info("huggingface: collecting new %ss (window_days=%s)", kind, artifacts_cfg.get("window_days", 2))
            yield from _collect_artifacts(kind, artifacts_cfg)
