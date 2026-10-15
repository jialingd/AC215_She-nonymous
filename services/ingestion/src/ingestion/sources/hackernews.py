"""Hacker News via the official Algolia search API (free, no key). IMPLEMENTED.

Record (one per story or comment):
    id            str   Algolia objectID
    kind          str   "post" | "comment"
    title         str   story title ("" for comments)
    text          str   story text or comment body (HTML)
    author        str
    created_utc   int   unix seconds
    points        int
    num_comments  int
    url           str   linked URL (often arXiv / GitHub)
    permalink     str   https://news.ycombinator.com/item?id=...
    story_id      int | None
    query         str   search query that found it
    synthetic     bool  False
"""

from __future__ import annotations

import json
import time
from typing import Iterable

from rp_common import get_logger

log = get_logger("ingestion")
HN_API = "https://hn.algolia.com/api/v1/search_by_date"


def _get_json(url: str, params: dict, retries: int = 3) -> dict:
    import urllib.parse
    import urllib.request

    full = f"{url}?{urllib.parse.urlencode(params)}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": "researchpulse/0.2 (AC215 course project)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read())
        except Exception as e:  # noqa: BLE001
            log.warning("HN request failed (%s), retry %d", e, attempt + 1)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"HN API unreachable: {url}")


def collect(cfg: dict) -> Iterable[dict]:
    """Stories + comments matching AI/ML queries from the last `days_back` days."""
    since = int(time.time()) - cfg["days_back"] * 86400
    tags = "(story,comment)" if cfg.get("include_comments") else "story"
    for q in cfg["queries"]:
        n, page = 0, 0
        while n < cfg["max_hits_per_query"]:
            data = _get_json(HN_API, {"query": q, "tags": tags, "numericFilters": f"created_at_i>{since}",
                                      "hitsPerPage": 100, "page": page})
            for h in data.get("hits", []):
                is_comment = "comment" in h.get("_tags", [])
                yield {
                    "id": h["objectID"],
                    "kind": "comment" if is_comment else "post",
                    "title": h.get("title") or h.get("story_title") or "",
                    "text": h.get("comment_text") or h.get("story_text") or "",
                    "author": h.get("author"),
                    "created_utc": h["created_at_i"],
                    "points": h.get("points") or 0,
                    "num_comments": h.get("num_comments") or 0,
                    "url": h.get("url") or h.get("story_url") or "",
                    "permalink": f"https://news.ycombinator.com/item?id={h['objectID']}",
                    "story_id": h.get("story_id"),
                    "query": q,
                    "synthetic": False,
                }
                n += 1
            page += 1
            if page >= data.get("nbPages", 0):
                break
            time.sleep(0.2)  # be polite (HN allows 10k req/hour)
        log.info("HN query %r: %d hits", q, n)
