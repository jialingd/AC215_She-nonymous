"""Hacker News via the official Algolia search API (free, no key). IMPLEMENTED.

What is collected (configs/pipeline.yaml -> ingestion.hackernews)
------------------------------------------------------------------
* Only stories that LINK TO RESEARCH: the story URL (or the text of an Ask/Show HN post) points to
  arXiv, Hugging Face, OpenReview or the NeurIPS / ICML / ICLR sites (`link_domains`). No topic
  keywords are needed: the link itself is the relevance filter.
* AI/ML focus: Hugging Face / OpenReview / conference links are AI/ML by construction. arXiv covers
  every field, so arXiv-linked stories are kept only if the paper's arXiv category is an AI/ML one
  (`arxiv_categories`, looked up in batches on the arXiv API). If that lookup fails the story is kept
  and marked `ai_check: "unverified"` rather than silently dropped.
* All comments of the kept stories (up to `max_comments_per_story`), so discussion volume is measured.
* A LAGGED WINDOW: items created between `window_start_days_ago` (60) and `window_end_days_ago` (30)
  days ago. By then points and comment counts have settled, so a post is not undercounted just
  because it is new.
* INCREMENTAL DAILY RUNS: days already collected are remembered in data/state/hackernews_days.json.
  The first run backfills the whole window (~31 days); every later run (one per night via cron) only
  fetches the day(s) that just entered the window. Weekends are collected like any other day.

Record (one per story or comment):
    id            str   Algolia objectID
    kind          str   "post" | "comment"
    title         str   story title (for comments: the parent story's title)
    text          str   story text or comment body (HTML)
    author        str
    created_utc   int   unix seconds
    points        int
    num_comments  int
    url           str   linked URL (stories) / parent story URL (comments)
    permalink     str   https://news.ycombinator.com/item?id=...
    story_id      int | None   parent story (comments)
    link_domains  list[str]    research domains linked by the (parent) story, e.g. ["arxiv.org"]
    arxiv_ids     list[str]    arXiv ids linked by the (parent) story
    ai_check      str   "arxiv_category" | "domain" | "unverified"
    collected_day str   "YYYY-MM-DD" (UTC day the item was created)
    synthetic     bool  False
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

from rp_common import DATA_ROOT, get_logger

log = get_logger("ingestion")
HN_API = "https://hn.algolia.com/api/v1/search_by_date"
ARXIV_API = "http://export.arxiv.org/api/query"
ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", re.I)
URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>]+", re.I)
DEFAULT_DOMAINS = ["arxiv.org", "huggingface.co", "hf.co", "openreview.net", "neurips.cc",
                   "papers.nips.cc", "nips.cc", "icml.cc", "proceedings.mlr.press", "iclr.cc"]


# --------------------------------------------------------------------------- HTTP
def _get(url: str, params: dict, retries: int = 3) -> bytes:
    import urllib.parse
    import urllib.request

    full = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": "researchpulse/0.3 (AC215 course project)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            log.warning("request failed (%s), retry %d: %s", e, attempt + 1, url)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"API unreachable: {url}")


def _get_json(url: str, params: dict) -> dict:
    return json.loads(_get(url, params))


# --------------------------------------------------------------------------- pure helpers (unit-tested)
def target_days(today: date, start_ago: int, end_ago: int, done: set[str]) -> list[date]:
    """Days in [today-start_ago, today-end_ago] that have not been collected yet, oldest first."""
    first, last = today - timedelta(days=start_ago), today - timedelta(days=end_ago)
    days, d = [], first
    while d <= last:
        if d.isoformat() not in done:
            days.append(d)
        d += timedelta(days=1)
    return days


def research_links(urls: Iterable[str], domains: list[str]) -> list[str]:
    """Research domains linked by any of the urls (host equals the domain or is a subdomain of it)."""
    found = []
    for u in urls:
        host = (urlparse(u).hostname or "").lower()
        for d in domains:
            if (host == d or host.endswith("." + d)) and d not in found:
                found.append(d)
    return found


def story_urls(hit: dict) -> list[str]:
    urls = [hit.get("url") or ""]
    urls += URL_IN_TEXT_RE.findall((hit.get("story_text") or "").replace("&#x2F;", "/"))
    return [u for u in urls if u]


def arxiv_ids_in(urls: Iterable[str]) -> list[str]:
    return sorted({m for u in urls for m in ARXIV_ID_RE.findall(u)})


def is_ai_paper(categories: list[str], allowed: list[str]) -> bool:
    return any(c in allowed for c in categories)


# --------------------------------------------------------------------------- state
def _state_path() -> Path:
    return DATA_ROOT / "state" / "hackernews_days.json"


def load_done() -> set[str]:
    p = _state_path()
    return set(json.loads(p.read_text())) if p.exists() else set()


def mark_done(days: Iterable[str]) -> None:
    p = _state_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(load_done() | set(days)), indent=0))


# --------------------------------------------------------------------------- arXiv category lookup
def arxiv_categories(ids: list[str]) -> dict[str, list[str]]:
    """{arxiv_id: [categories]} via the arXiv API, 100 ids per request (1 request / 3 s policy)."""
    import xml.etree.ElementTree as ET

    ns = {"a": "http://www.w3.org/2005/Atom"}
    out: dict[str, list[str]] = {}
    for i in range(0, len(ids), 100):
        batch = ids[i:i + 100]
        root = ET.fromstring(_get(ARXIV_API, {"id_list": ",".join(batch), "max_results": len(batch)}))
        for e in root.findall("a:entry", ns):
            aid = re.sub(r"v\d+$", "", (e.findtext("a:id", "", ns) or "").rsplit("/", 1)[-1])
            out[aid] = [c.get("term") for c in e.findall("a:category", ns)]
        time.sleep(3)
    return out


# --------------------------------------------------------------------------- collection
def _stories_for_day(day: date, domains: list[str], cfg: dict) -> list[dict]:
    start = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())
    end = start + 86400
    seen, stories = set(), []
    for d in domains:
        page = 0
        while True:
            data = _get_json(HN_API, {
                "query": d, "tags": "story", "restrictSearchableAttributes": "url,story_text",
                "numericFilters": f"created_at_i>={start},created_at_i<{end},points>={cfg.get('min_points', 0)}",
                "hitsPerPage": 100, "page": page,
            })
            for h in data.get("hits", []):
                if h["objectID"] in seen:
                    continue
                urls = story_urls(h)
                links = research_links(urls, domains)
                if links:  # Algolia matches tokens loosely: keep only real links to research domains
                    seen.add(h["objectID"])
                    stories.append({**h, "_links": links, "_arxiv": arxiv_ids_in(urls)})
            page += 1
            if page >= data.get("nbPages", 0):
                break
            time.sleep(0.2)
    return stories


def _ai_filter(stories: list[dict], allowed: list[str]) -> list[dict]:
    """Keep non-arXiv research links as-is; keep arXiv-only stories whose paper is AI/ML."""
    need = sorted({a for s in stories if set(s["_links"]) <= {"arxiv.org"} for a in s["_arxiv"]})
    cats: dict[str, list[str]] | None = None
    if need:
        try:
            cats = arxiv_categories(need)
        except Exception as e:  # noqa: BLE001
            log.warning("arXiv category lookup failed (%s): keeping arXiv stories unverified", e)
    kept = []
    for s in stories:
        if not set(s["_links"]) <= {"arxiv.org"}:
            s["_ai_check"] = "domain"
        elif cats is None or not s["_arxiv"]:
            s["_ai_check"] = "unverified"
        elif any(is_ai_paper(cats.get(a, []), allowed) for a in s["_arxiv"]):
            s["_ai_check"] = "arxiv_category"
        else:
            continue
        kept.append(s)
    return kept


def _story_record(s: dict, day: date) -> dict:
    return {
        "id": s["objectID"], "kind": "post", "title": s.get("title") or "",
        "text": s.get("story_text") or "", "author": s.get("author"), "created_utc": s["created_at_i"],
        "points": s.get("points") or 0, "num_comments": s.get("num_comments") or 0,
        "url": s.get("url") or "", "permalink": f"https://news.ycombinator.com/item?id={s['objectID']}",
        "story_id": None, "link_domains": s["_links"], "arxiv_ids": s["_arxiv"],
        "ai_check": s["_ai_check"], "collected_day": day.isoformat(), "synthetic": False,
    }


def _comments(s: dict, day: date, limit: int) -> Iterable[dict]:
    page, n = 0, 0
    while n < limit:
        data = _get_json(HN_API, {"tags": f"comment,story_{s['objectID']}", "hitsPerPage": 100, "page": page})
        for c in data.get("hits", []):
            yield {
                "id": c["objectID"], "kind": "comment", "title": s.get("title") or "",
                "text": c.get("comment_text") or "", "author": c.get("author"),
                "created_utc": c["created_at_i"], "points": c.get("points") or 0, "num_comments": 0,
                "url": s.get("url") or "", "permalink": f"https://news.ycombinator.com/item?id={c['objectID']}",
                "story_id": int(s["objectID"]), "link_domains": s["_links"], "arxiv_ids": s["_arxiv"],
                "ai_check": s["_ai_check"], "collected_day": day.isoformat(), "synthetic": False,
            }
            n += 1
            if n >= limit:
                return
        page += 1
        if page >= data.get("nbPages", 0):
            return
        time.sleep(0.2)


def collect(cfg: dict) -> Iterable[dict]:
    domains = cfg.get("link_domains") or DEFAULT_DOMAINS
    allowed = cfg.get("arxiv_categories") or ["cs.LG", "cs.CL", "cs.CV", "cs.AI", "stat.ML"]
    today = datetime.now(timezone.utc).date()
    days = target_days(today, cfg.get("window_start_days_ago", 60), cfg.get("window_end_days_ago", 30),
                       set() if os.environ.get("HN_FORCE_REFETCH") == "1" else load_done())
    days = days[: cfg.get("max_days_per_run", 31)]
    if not days:
        log.info("HN: every day in the window is already collected -> nothing to do")
        return
    log.info("HN: collecting %d day(s) %s .. %s", len(days), days[0], days[-1])
    for day in days:
        stories = _ai_filter(_stories_for_day(day, domains, cfg), allowed)
        n_comments = 0
        for s in stories:
            yield _story_record(s, day)
            if cfg.get("include_comments", True):
                for c in _comments(s, day, cfg.get("max_comments_per_story", 200)):
                    n_comments += 1
                    yield c
        mark_done([day.isoformat()])
        log.info("HN %s: %d research-linked AI/ML stories, %d comments", day, len(stories), n_comments)
