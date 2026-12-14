"""The fresh feed of the hot list: the discussion posts of the last days, with TODAY's numbers.

Why a second feed: everything in raw/ and the warehouse is collected 7 days after it was written, because the forecast
needs counts that no longer change. "Hot right now" needs the opposite: this week, with the points a story has now.
So every ingestion run also writes this small feed. It is its own snapshot family and never reaches raw/ or the
warehouse: the forecast's data is untouched.

    fresh/<id>/posts.jsonl     one post per line, already in the warehouse's column names:
                               post_id, platform (hn | hf_article), community, author, created_at, title, score,
                               points_pct, sample_weight, url
    fresh/<id>/embeddings.npy  one row per post, same order (the topic model's encoder and text length, so the
                               posts can be put into the hot list's topics)
    fresh/<id>/manifest.json   params: asof (today, UTC), days, embedding model; fresh/LATEST

Hacker News: the stories of the last `days` days, fetched now through the same code as the nightly collector (same
AI/ML filter, same day-relative popularity tiers), without the collector's state: a day is fetched again every night
and its points grow until it leaves the window. A story of the last hours has few points yet, but it is ranked
within its own day, like every other story.
Hugging Face articles: the newest pages of the blog and community lists (titles and upvotes, no article pages).
A failing Hugging Face request only drops the articles; a failing Hacker News request drops the run: no feed is
written and the hot list keeps yesterday's.

Run by ingestion/main.py at the end of every run (never fails it), or alone: python -m ingestion.fresh
Next step: trends/hot_fresh.py (trends image) scores the feed -> hot/<id>/hot.json.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta, timezone

import numpy as np
from rp_common import Manifest, get_logger, load_config, new_snapshot_id, remote, set_latest, stage_dir, write_manifest

from ingestion.sources import hackernews, hf_articles

log = get_logger("fresh")
STAGE = "fresh"
DEFAULTS = {"enabled": True, "days": 8}   # 8 = the hot list's 7-day window + today, which is not over yet
HF_PAID_PLANS = ("enterprise", "team", "plus")   # as in preprocessing/sources.py: these organisations are hf/org


def recent_days(today: date, n: int) -> list[date]:
    """The last n days, oldest first, ending today."""
    return [today - timedelta(days=i) for i in range(n - 1, -1, -1)]


def _strip_html(t: str) -> str:
    t = re.sub(r"<a [^>]*href=\"([^\"]+)\"[^>]*>.*?</a>", r" \1 ", t or "")
    return re.sub(r"<[^>]+>", " ", t)


def hn_post(r: dict) -> dict:
    """A collector record (hackernews._record) -> a feed row. `text` is what preprocessing makes of a story."""
    return {
        "post_id": f"hn:{r['id']}", "platform": "hn", "community": "hackernews", "author": r.get("author"),
        "created_at": datetime.fromtimestamp(int(r["created_utc"]), tz=timezone.utc).isoformat(),
        "title": r.get("title") or "", "score": int(r.get("points") or 0), "points_pct": r.get("points_pct"),
        "sample_weight": float(r.get("sample_weight") or 1.0), "url": r.get("permalink"),
        "text": f"{r.get('title') or ''}\n{_strip_html(r.get('text') or '')} {r.get('url') or ''}".strip(),
    }


def utc_iso(value: str) -> str:
    """One timestamp format for the whole feed (the Hub writes 2026-12-10T10:00:00.000Z, we write +00:00)."""
    return datetime.fromisoformat(str(value).replace("Z", "+00:00")).astimezone(timezone.utc).isoformat()


def hf_post(row: dict) -> dict:
    """A collector row (hf_articles.article_row) -> a feed row; community as preprocessing assigns it."""
    paid = row.get("author_type") == "org" and str(row.get("author_plan") or "").lower() in HF_PAID_PLANS
    community = "blog" if row.get("section") == "main" else "org" if paid else "community"
    return {
        "post_id": f"hf:{row['id']}", "platform": "hf_article", "community": f"hf/{community}",
        "author": row.get("author"), "created_at": utc_iso(row["created_at"]), "title": row.get("title") or "",
        "score": int(row.get("likes") or 0), "points_pct": None, "sample_weight": 1.0, "url": row.get("url"),
        "text": f"{row.get('title') or ''}\n{' '.join(row.get('tags') or [])} {row.get('url') or ''}".strip(),
    }


def hn_posts(cfg: dict, days: list[date]) -> list[dict]:
    return [hn_post(r) for r in hackernews.recent_records(cfg, days)]


def hf_posts(cfg: dict, days: list[date]) -> list[dict]:
    """Articles published on `days`: the lists are newest first, so only their first pages are read."""
    wanted, first = {d.isoformat() for d in days}, days[0].isoformat()
    sections = ["main"] + (["community"] if (cfg.get("community") or {}).get("enabled", True) else [])
    seen, out = set(), []
    for section in sections:
        for items in hf_articles._pages(section, first, cfg):
            for item in items:
                if hf_articles._day(item) not in wanted:
                    continue
                row = hf_articles.article_row(item, section)
                if row["id"] in seen or not hf_articles.keep(row, cfg):
                    continue
                seen.add(row["id"])
                out.append(hf_post(row))
    return out


def embed(posts: list[dict], topic_cfg: dict) -> np.ndarray:
    """Embeddings like the topic model's: same encoder, the first `embed_max_chars` characters of the text."""
    from rp_common.embeddings import Embedder

    n = int(topic_cfg.get("embed_max_chars") or 0)
    texts = [p["text"][:n] if n else p["text"] for p in posts]
    model = topic_cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    return np.asarray(Embedder(topic_cfg.get("embedding_backend", "fastembed"), model).embed(texts), dtype=np.float32)


def run(config: dict | None = None, today: date | None = None, embed_fn=embed) -> dict:
    """Fetch, embed, write fresh/<id>/ and move fresh/LATEST. Returns {"status": ..., "posts": n, ...}."""
    config = config if config is not None else load_config()
    ing = config.get("ingestion") or {}
    c = {**DEFAULTS, **(ing.get("fresh") or {})}
    if not c["enabled"]:
        return {"status": "disabled"}
    today = today or datetime.now(timezone.utc).date()
    days = recent_days(today, int(c["days"]))
    posts = hn_posts(ing.get("hackernews") or {}, days)   # raises: without Hacker News there is no hot list
    n_hn = len(posts)
    hf_cfg = ing.get("hf_articles") or {}
    if hf_cfg.get("enabled", False):
        try:
            posts += hf_posts(hf_cfg, days)
        except Exception as e:  # noqa: BLE001 - the list is mainly Hacker News: go on without the articles
            log.warning("fresh Hugging Face articles failed (%s: %s) -> Hacker News only tonight", type(e).__name__, e)
    if not posts:
        log.warning("no fresh posts for %s .. %s -> no feed written", days[0], days[-1])
        return {"status": "empty", "posts": 0}
    topic_cfg = config.get("topic_model") or {}
    emb = embed_fn(posts, topic_cfg)
    if emb.shape[0] != len(posts):
        raise ValueError(f"{len(posts)} posts but {emb.shape[0]} embeddings")

    feed_id = new_snapshot_id()
    out = stage_dir(STAGE, feed_id)
    with open(out / "posts.jsonl", "w") as f:
        for p in posts:
            f.write(json.dumps({k: v for k, v in p.items() if k != "text"}, ensure_ascii=False) + "\n")
    np.save(out / "embeddings.npy", emb)
    m = Manifest(snapshot_id=feed_id, stage=STAGE, params={
        **c, "asof": today.isoformat(), "first_day": days[0].isoformat(),
        "embedding_model": topic_cfg.get("embedding_model"), "embed_max_chars": topic_cfg.get("embed_max_chars")})
    m.add_file(out / "posts.jsonl", rows=len(posts))
    m.add_file(out / "embeddings.npy", rows=int(emb.shape[0]))
    m.metrics = {"posts": len(posts), "hn": n_hn, "hf_article": len(posts) - n_hn,
                 "hn_notable": sum(1 for p in posts[:n_hn] if p["sample_weight"] == 1.0)}
    write_manifest(m)
    set_latest(STAGE, feed_id)
    remote.push(f"{STAGE}/{feed_id}", f"{STAGE}/LATEST")
    log.info("fresh/%s: %d posts of %s .. %s (%s)", feed_id, len(posts), days[0], days[-1], m.metrics)
    return {"status": "written", "fresh_snapshot": feed_id, **m.metrics}


if __name__ == "__main__":
    run()
