"""Models / Datasets / Spaces collectors: the "people are building it" signal.

Endpoints (public):
  GET /api/models | /api/datasets | /api/spaces
      search | filter (tag) | sort=createdAt | direction=-1 | limit   (+ Link-header pagination)
  GET /api/trending?type=(model|dataset|space)&limit<=20   -- HF's own trending ranking

Field names below were checked against a live run on 2026-10-16:
  models:   id, author, createdAt, downloads, likes, tags, pipeline_tag, library_name,
            numParameters   (no description/card text on the list endpoint)
  datasets: id, author, createdAt, lastModified, downloads, likes, tags, description
  spaces:   id, author, createdAt, likes, tags, sdk, title, shortDescription,
            ai_short_description, ai_category
The untouched API item is kept under "raw" on every row.

Time window: results are newest-first, so each search/tag query is paged until an item
is older than `window_days`. High-volume tags (e.g. text-generation) can exceed
`max_pages_per_query` -- that query is then logged and recorded in TRUNCATED, and its
count for the window is a lower bound, not a true volume.
"""
from __future__ import annotations

import datetime as dt
import logging
from typing import Any, Iterable

from client import build_url, get_json, get_page

log = logging.getLogger("huggingface")

ARTIFACT_TYPES = ("model", "dataset", "space")
_ENDPOINT = {"model": "/api/models", "dataset": "/api/datasets", "space": "/api/spaces"}
_URL_PREFIX = {"model": "", "dataset": "datasets/", "space": "spaces/"}

# (kind, query label) -> pages fetched, for queries that hit max_pages before the window ended
TRUNCATED: dict[str, int] = {}


def _text(kind: str, item: dict[str, Any]) -> str:
    card = item.get("cardData") if isinstance(item.get("cardData"), dict) else {}
    parts = [
        item.get("title") if kind == "space" else None,
        item.get("shortDescription"),
        item.get("ai_short_description"),
        item.get("description"),
        card.get("description"),
    ]
    seen, out = set(), []
    for p in parts:
        if p and p not in seen:
            seen.add(p)
            out.append(p.strip())
    return "\n".join(out)


def _artifact_row(kind: str, item: dict[str, Any], query: str | None = None) -> dict[str, Any]:
    item = item or {}
    _id = item.get("id") or item.get("modelId") or ""
    author = item.get("author") or (_id.split("/")[0] if "/" in _id else None)
    return {
        "id": _id or None,
        "kind": kind,
        "author": author,
        "tags": item.get("tags", []),
        "pipeline_tag": item.get("pipeline_tag"),
        "library_name": item.get("library_name"),
        "sdk": item.get("sdk"),
        "ai_category": item.get("ai_category"),
        "num_parameters": item.get("numParameters"),
        "created_at": item.get("createdAt"),
        "last_modified": item.get("lastModified"),
        "downloads": item.get("downloads", 0),
        "likes": item.get("likes", 0),
        "private": item.get("private", False),
        "card_text": _text(kind, item),
        "url": f"https://huggingface.co/{_URL_PREFIX[kind]}{_id}" if _id else None,
        "search_query": query,
        "synthetic": False,
        "raw": item,
    }


def _rows_from_response(data: Any, kind: str) -> list[dict]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get(f"{kind}s") or data.get("items") or data.get("recentlyTrending") or []
    return []


def _cutoff_iso(window_days: float) -> str:
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=window_days)
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def _paged_newest(kind: str, params: dict, label: str, cfg: dict) -> Iterable[dict]:
    cutoff = _cutoff_iso(cfg.get("window_days", 2))
    max_pages = cfg.get("max_pages_per_query", 10)
    url: str | None = build_url(_ENDPOINT[kind], params)
    pages = 0
    while url:
        data, next_url = get_page(url)
        pages += 1
        reached_window_end = False
        for item in _rows_from_response(data, kind):
            created = item.get("createdAt")
            if created and created < cutoff:
                reached_window_end = True
                break
            yield _artifact_row(kind, item, query=label)
        if reached_window_end or not next_url:
            return
        if pages >= max_pages:
            TRUNCATED[f"{kind}:{label}"] = pages
            log.warning("%s %r: hit max_pages_per_query=%d before the %s-day window ended "
                        "(count is a lower bound)", kind, label, max_pages, cfg.get("window_days", 2))
            return
        url = next_url


def collect_artifacts(kind: str, cfg: dict) -> Iterable[dict]:
    """Artifacts created within the last `window_days`, per search term and per Hub tag."""
    base = {"sort": "createdAt", "direction": -1, "limit": cfg.get("per_query_limit", 100)}
    for q in cfg.get("search_queries", []):
        yield from _paged_newest(kind, {**base, "search": q}, q, cfg)
    for tag in cfg.get("tags", []):
        yield from _paged_newest(kind, {**base, "filter": tag}, f"tag:{tag}", cfg)


def collect_trending(kind: str, cfg: dict) -> Iterable[dict]:
    """HF's own trending ranking for this artifact type (not time-windowed)."""
    limit = min(int(cfg.get("trending_limit", 20)), 20)  # API rejects limit > 20 (HTTP 400)
    data = get_json("/api/trending", {"type": kind, "limit": limit})
    for item in _rows_from_response(data, kind):
        inner = item.get("repoData") if isinstance(item, dict) and isinstance(item.get("repoData"), dict) else item
        yield _artifact_row(kind, inner, query="trending")
