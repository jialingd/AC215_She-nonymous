"""Hacker News via the official Algolia search API (free, no key). IMPLEMENTED.

What is collected (configs/pipeline.yaml -> ingestion.hackernews)
------------------------------------------------------------------
1. LINK FILTER (required): the story URL, or a link inside the text of an Ask/Show HN post, points to
   arXiv, Hugging Face, OpenReview or the NeurIPS / ICML / ICLR sites (`link_domains`).
2. AI/ML FILTER (no hand-written topic keyword list per query). A linked story is kept if ANY of:
     domain          it links to Hugging Face / OpenReview / a conference site (AI/ML by construction)
     arxiv_category  a linked arXiv paper carries an AI/ML category tag (`arxiv_categories`, e.g. cs.LG)
     title_keyword   the HN title mentions AI/ML (`title_terms`: AI, ML, LLM, GPT, neural, diffusion ...)
   arXiv stories that pass none of them (physics, math, ...) are dropped. If the arXiv lookup fails,
   a story without an AI title is kept and marked `ai_check: "unverified"` instead of being lost.
3. `min_points`: drops submissions nobody upvoted (1 point = only the submitter's own vote).
4. All comments of each kept story (one /items request per story, up to `max_comments_per_story`).

WHEN: a lagged window, `window_start_days_ago` (1095 = 3 years) .. `window_end_days_ago` (30). Posts
younger than 30 days are not collected yet, so their points / comment counts have settled and new posts
are not undercounted. Collected days are remembered in data/state/hackernews_days.json: the first run
backfills the 3 years (queried in `chunk_days` blocks), and every nightly run (cron, `just schedule`) only
fetches the day that has just turned 30 days old. HN posts every day, weekends included.

SIGNALS kept per story: points, num_comments (and the comments themselves), day_rank (rank by points
among that day's collected stories), hn_type (story / ask_hn / show_hn). HN's historical front-page
position is not available from any public API, so day_rank is our rank signal.

Record (one per story or comment):
    id            str   Algolia objectID
    kind          str   "post" | "comment"
    title         str   story title (for comments: the parent story's title)
    text          str   story text or comment body (HTML)
    author        str
    created_utc   int   unix seconds
    points        int   story points (comments: 0, HN hides comment scores)
    num_comments  int   story comment count (comments: 0)
    day_rank      int | None   story rank by points within its UTC day (comments: parent's rank)
    hn_type       str   "story" | "ask_hn" | "show_hn" | "comment"
    url           str   linked URL (stories) / parent story URL (comments)
    permalink     str   https://news.ycombinator.com/item?id=...
    story_id      int | None   parent story (comments)
    link_domains  list[str]    research domains linked by the (parent) story, e.g. ["arxiv.org"]
    arxiv_ids     list[str]    arXiv ids linked by the (parent) story
    ai_check      str   "domain" | "arxiv_category" | "title_keyword" | "unverified"
    collected_day str   "YYYY-MM-DD" (UTC day the story was created)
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
HN_SEARCH = "https://hn.algolia.com/api/v1/search_by_date"
HN_ITEM = "https://hn.algolia.com/api/v1/items/{}"
ARXIV_API = "http://export.arxiv.org/api/query"
ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", re.I)
URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>]+", re.I)
DEFAULT_DOMAINS = ["arxiv.org", "huggingface.co", "hf.co", "openreview.net", "neurips.cc",
                   "papers.nips.cc", "nips.cc", "icml.cc", "proceedings.mlr.press", "iclr.cc"]
DEFAULT_CATEGORIES = ["cs.LG", "cs.CL", "cs.CV", "cs.AI", "cs.RO", "cs.IR", "cs.NE", "stat.ML"]
DEFAULT_TITLE_TERMS = [
    "ai", "a.i.", "ml", "llm", "llms", "gpt", "artificial intelligence", "machine learning", "deep learning",
    "neural", "transformer", "transformers", "language model", "language models", "diffusion",
    "reinforcement learning", "rlhf", "agent", "agents", "agentic", "embedding", "embeddings",
    "fine-tuning", "finetuning", "lora", "rag", "multimodal", "vision-language", "vlm", "chatbot",
    "bert", "mixture of experts", "moe", "reasoning model", "pretraining", "computer vision",
]


# --------------------------------------------------------------------------- HTTP
def _get(url: str, params: dict | None = None, retries: int = 3) -> bytes:
    import urllib.parse
    import urllib.request

    full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": "researchpulse/0.4 (AC215 course project)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            log.warning("request failed (%s), retry %d: %s", e, attempt + 1, url)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"API unreachable: {url}")


def _get_json(url: str, params: dict | None = None) -> dict:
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


def day_blocks(days: list[date], chunk: int) -> list[list[date]]:
    """Group days into blocks of consecutive dates (at most `chunk` long) -> one API time range each."""
    blocks: list[list[date]] = []
    for d in days:
        if blocks and len(blocks[-1]) < chunk and d - blocks[-1][-1] == timedelta(days=1):
            blocks[-1].append(d)
        else:
            blocks.append([d])
    return blocks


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


def title_is_ai(title: str, terms: list[str]) -> bool:
    """Whole-word / whole-phrase match, case-insensitive ("AI" matches, "said" or "email" do not)."""
    t = (title or "").lower()
    return any(re.search(r"(?<![\w.])" + re.escape(term) + r"(?![\w])", t) for term in terms)


def hn_type(tags: list[str]) -> str:
    return "ask_hn" if "ask_hn" in tags else "show_hn" if "show_hn" in tags else "story"


def ai_check(links: list[str], arxiv_ids: list[str], title: str, cats: dict | None,
             allowed: list[str], terms: list[str]) -> str | None:
    """Why a research-linked story counts as AI/ML, or None if it does not (-> dropped)."""
    if not set(links) <= {"arxiv.org"}:
        return "domain"
    if cats is not None and any(is_ai_paper(cats.get(a, []), allowed) for a in arxiv_ids):
        return "arxiv_category"
    if title_is_ai(title, terms):
        return "title_keyword"
    if cats is None or not arxiv_ids:
        return "unverified"
    return None


def add_day_rank(stories: list[dict]) -> None:
    """Rank stories by points within each UTC day (1 = most points)."""
    by_day: dict[str, list[dict]] = {}
    for s in stories:
        by_day.setdefault(s["_day"], []).append(s)
    for group in by_day.values():
        for i, s in enumerate(sorted(group, key=lambda s: -(s.get("points") or 0)), start=1):
            s["_rank"] = i


def flatten_comments(node: dict, limit: int) -> list[dict]:
    """Depth-first list of the comments in an /items/<id> tree (skips deleted ones)."""
    out, stack = [], list(reversed(node.get("children") or []))
    while stack and len(out) < limit:
        c = stack.pop()
        if c.get("type") == "comment" and c.get("text"):
            out.append(c)
        stack.extend(reversed(c.get("children") or []))
    return out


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
def _stories_in_range(first: date, last: date, domains: list[str], min_points: int) -> list[dict]:
    """Stories created in [first, last] (UTC days) that link to a research domain."""
    start = int(datetime(first.year, first.month, first.day, tzinfo=timezone.utc).timestamp())
    end = int(datetime(last.year, last.month, last.day, tzinfo=timezone.utc).timestamp()) + 86400
    seen, stories = set(), []
    for d in domains:
        page = 0
        while True:
            data = _get_json(HN_SEARCH, {
                "query": d, "tags": "story", "restrictSearchableAttributes": "url,story_text",
                "numericFilters": f"created_at_i>={start},created_at_i<{end},points>={min_points}",
                "hitsPerPage": 1000, "page": page,
            })
            for h in data.get("hits", []):
                if h["objectID"] in seen:
                    continue
                urls = story_urls(h)
                links = research_links(urls, domains)
                if links:  # Algolia matches tokens loosely: keep only real links to research domains
                    seen.add(h["objectID"])
                    day = datetime.fromtimestamp(h["created_at_i"], tz=timezone.utc).date().isoformat()
                    stories.append({**h, "_links": links, "_arxiv": arxiv_ids_in(urls), "_day": day})
            page += 1
            if page >= data.get("nbPages", 0):
                break
            time.sleep(0.2)
        time.sleep(0.2)
    return stories


def _ai_filter(stories: list[dict], allowed: list[str], terms: list[str]) -> list[dict]:
    need = sorted({a for s in stories if set(s["_links"]) <= {"arxiv.org"} for a in s["_arxiv"]})
    cats: dict[str, list[str]] | None = {}
    if need:
        try:
            cats = arxiv_categories(need)
        except Exception as e:  # noqa: BLE001
            log.warning("arXiv category lookup failed (%s): using the title check only", e)
            cats = None
    kept = []
    for s in stories:
        why = ai_check(s["_links"], s["_arxiv"], s.get("title") or "", cats, allowed, terms)
        if why:
            s["_ai_check"] = why
            kept.append(s)
    return kept


def _base(s: dict) -> dict:
    return {"url": s.get("url") or "", "link_domains": s["_links"], "arxiv_ids": s["_arxiv"],
            "ai_check": s["_ai_check"], "day_rank": s["_rank"], "collected_day": s["_day"], "synthetic": False}


def _story_record(s: dict) -> dict:
    return {
        "id": s["objectID"], "kind": "post", "title": s.get("title") or "",
        "text": s.get("story_text") or "", "author": s.get("author"), "created_utc": s["created_at_i"],
        "points": s.get("points") or 0, "num_comments": s.get("num_comments") or 0,
        "hn_type": hn_type(s.get("_tags") or []),
        "permalink": f"https://news.ycombinator.com/item?id={s['objectID']}", "story_id": None, **_base(s),
    }


def _comments(s: dict, limit: int) -> list[dict]:
    if not s.get("num_comments"):
        return []
    tree = _get_json(HN_ITEM.format(s["objectID"]))
    time.sleep(0.1)
    return [{
        "id": str(c["id"]), "kind": "comment", "title": s.get("title") or "", "text": c.get("text") or "",
        "author": c.get("author"), "created_utc": c.get("created_at_i"), "points": 0, "num_comments": 0,
        "hn_type": "comment", "permalink": f"https://news.ycombinator.com/item?id={c['id']}",
        "story_id": int(s["objectID"]), **_base(s),
    } for c in flatten_comments(tree, limit)]


def collect(cfg: dict) -> Iterable[dict]:
    domains = cfg.get("link_domains") or DEFAULT_DOMAINS
    allowed = cfg.get("arxiv_categories") or DEFAULT_CATEGORIES
    terms = [t.lower() for t in (cfg.get("title_terms") or DEFAULT_TITLE_TERMS)]
    today = datetime.now(timezone.utc).date()
    days = target_days(today, cfg.get("window_start_days_ago", 1095), cfg.get("window_end_days_ago", 30),
                       set() if os.environ.get("HN_FORCE_REFETCH") == "1" else load_done())
    days = days[: cfg.get("max_days_per_run", 1100)]
    if not days:
        log.info("HN: every day in the window is already collected -> nothing to do")
        return
    log.info("HN: collecting %d day(s) %s .. %s", len(days), days[0], days[-1])
    for block in day_blocks(days, cfg.get("chunk_days", 7)):
        stories = _ai_filter(_stories_in_range(block[0], block[-1], domains, cfg.get("min_points", 2)),
                             allowed, terms)
        add_day_rank(stories)
        n_comments = 0
        for s in stories:
            yield _story_record(s)
            if cfg.get("include_comments", True):
                for c in _comments(s, cfg.get("max_comments_per_story", 50)):
                    n_comments += 1
                    yield c
        mark_done(d.isoformat() for d in block)
        log.info("HN %s..%s: %d research-linked AI/ML stories, %d comments", block[0], block[-1],
                 len(stories), n_comments)
