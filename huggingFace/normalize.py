"""Preview-only mapping from raw Hugging Face rows to ResearchPulse's shared post
schema (see services/preprocessing/src/preprocessing/main.py::SCHEMA). This is NOT
wired into the real pipeline -- it's a reference so whoever adds a
`normalize_huggingface()` to the preprocessing stage has a verified starting point.
`author_hash` is deliberately left null: the real salted SHA-256 hashing happens in
preprocessing, not here.
"""
from __future__ import annotations

import re
from typing import Any, Iterable

SCHEMA = [
    "post_id", "platform", "kind", "community", "author_hash", "created_at", "text",
    "title", "score", "num_comments", "url", "arxiv_ids", "github_urls", "synthetic",
    "snapshot_id",
]
ARXIV_RE = re.compile(r"(\d{4}\.\d{4,5})")
GITHUB_RE = re.compile(r"https?://github\.com/[\w.-]+/[\w.-]+")


def normalize_daily_papers(rows: Iterable[dict[str, Any]], snapshot_id: str) -> list[dict]:
    out = []
    for r in rows:
        text = r.get("summary") or ""
        github = {r["github_repo"]} if r.get("github_repo") else set(GITHUB_RE.findall(text))
        out.append({
            "post_id": f"huggingface:paper:{r.get('id')}",
            "platform": "huggingface",
            "kind": "paper",
            "community": "huggingface:papers",
            "author_hash": None,
            # submitted_at = day it hit the HF feed (what the time series should count);
            # published_at = arXiv date, kept as fallback for search results
            "created_at": r.get("submitted_at") or r.get("published_at"),
            "text": text,
            "title": r.get("title", ""),
            "score": r.get("upvotes", 0),
            "num_comments": r.get("num_comments", 0),
            "url": r.get("url"),
            "arxiv_ids": [r["arxiv_id"]] if r.get("arxiv_id") else [],
            "github_urls": sorted(github),
            "synthetic": False,
            "snapshot_id": snapshot_id,
        })
    return out


def normalize_artifacts(rows: Iterable[dict[str, Any]], snapshot_id: str) -> list[dict]:
    out = []
    for r in rows:
        text = r.get("card_text") or ""
        community = f"tag:{r['pipeline_tag']}" if r.get("pipeline_tag") else (r.get("search_query") or f"huggingface:{r.get('kind')}")
        out.append({
            "post_id": f"huggingface:{r.get('kind')}:{r.get('id')}",
            "platform": "huggingface",
            "kind": r.get("kind"),
            "community": community,
            "author_hash": None,
            "created_at": r.get("created_at"),
            "text": text,
            "title": r.get("id", ""),
            "score": r.get("likes", 0),
            "num_comments": 0,
            "url": r.get("url"),
            "arxiv_ids": ARXIV_RE.findall(text),
            "github_urls": GITHUB_RE.findall(text),
            "synthetic": False,
            "snapshot_id": snapshot_id,
        })
    return out
