"""Daily Papers + paper-search collectors.

Endpoints (public, unofficial-but-stable -- not in HF's published OpenAPI spec):
  GET /api/daily_papers      date | week | month | p | limit | sort=(trending|publishedAt)
  GET /api/papers/search     q (<=250 chars) | limit
  GET /api/papers/{arxiv_id} single-paper detail (confirmed fields: authors, summary,
                             project page, github repo, org, upvotes)

Field names were checked against a live run on 2026-10-16: the useful fields live under
item["paper"] (id, title, summary, authors, upvotes, submittedOnDailyAt, ai_keywords,
githubRepo, githubStars, projectPage, organization); numComments is on the outer item.
The untouched API item is kept under "raw" on every row.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Iterable

from client import get_json


def _paper_row(item: dict[str, Any], query: str | None = None) -> dict[str, Any]:
    paper = item.get("paper") if isinstance(item.get("paper"), dict) else item
    arxiv_id = paper.get("id") or item.get("id") or ""
    authors = paper.get("authors") or []
    author_names = [a.get("name") if isinstance(a, dict) else a for a in authors]
    return {
        "id": arxiv_id,
        "arxiv_id": arxiv_id,
        "title": paper.get("title") or item.get("title") or "",
        "summary": paper.get("summary") or paper.get("ai_summary") or "",
        "authors": author_names,
        "published_at": paper.get("publishedAt") or item.get("publishedAt"),
        # date the paper was posted to the HF daily feed -- use this (not published_at)
        # for daily time series; published_at is the arXiv date and can be weeks earlier
        "submitted_at": paper.get("submittedOnDailyAt") or item.get("submittedOnDailyAt"),
        "upvotes": paper.get("upvotes", item.get("upvotes", 0)),
        "num_comments": item.get("numComments", item.get("commentCount", 0)),
        "ai_keywords": paper.get("ai_keywords") or [],
        "organization": (paper.get("organization") or item.get("organization") or {}).get("name"),
        "github_repo": paper.get("githubRepo") or item.get("githubRepo"),
        "github_stars": paper.get("githubStars", 0),
        "project_page": paper.get("projectPage") or item.get("projectPage"),
        "url": f"https://huggingface.co/papers/{arxiv_id}" if arxiv_id else None,
        "search_query": query,
        "synthetic": False,
        "raw": item,
    }


def _rows_from_response(data: Any) -> list[dict]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        return data.get("papers") or data.get("dailyPapers") or []
    return []


def collect_papers_for_date(date: str, page_size: int = 100, max_pages: int = 5) -> tuple[list[dict], bool]:
    """Every paper posted to the feed on `date` (YYYY-MM-DD), paging with p=0,1,... until a
    short page. Returns (rows, truncated); truncated=True means max_pages ran out first.
    Raises on a failed request, so callers never get a partial day."""
    page_size = min(int(page_size), 100)  # API max is 100
    rows: list[dict] = []
    for page in range(max_pages):
        items = _rows_from_response(get_json("/api/daily_papers", {"date": date, "limit": page_size, "p": page}))
        rows += [_paper_row(item) for item in items]
        if len(items) < page_size:
            return rows, False
    return rows, True


def collect_daily_papers(cfg: dict) -> Iterable[dict]:
    """Walk the daily-papers feed for the last `days_back` days (one date at a time,
    which gives a clean daily time series), or page through `sort` if days_back is unset."""
    page_size = min(int(cfg.get("page_size", 100)), 100)  # API max is 100
    days_back = cfg.get("days_back")
    if days_back:
        for d in range(days_back):
            date = (dt.date.today() - dt.timedelta(days=d)).isoformat()
            rows, _ = collect_papers_for_date(date, page_size, cfg.get("max_pages_per_day", 5))
            yield from rows
    else:
        sort = cfg.get("sort", "trending")
        for page in range(cfg.get("max_pages", 5)):
            data = get_json("/api/daily_papers", {"p": page, "limit": page_size, "sort": sort})
            rows = _rows_from_response(data)
            if not rows:
                break
            yield from (_paper_row(item) for item in rows)


def collect_paper_search(cfg: dict) -> Iterable[dict]:
    for q in cfg.get("search_queries", []):
        data = get_json("/api/papers/search", {"q": q[:250], "limit": cfg.get("search_limit", 50)})
        yield from (_paper_row(item, query=q) for item in _rows_from_response(data))
