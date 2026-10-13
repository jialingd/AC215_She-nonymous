"""Ingestion container: collect raw Reddit + X posts into a versioned raw snapshot.

Output: data/raw/<snapshot_id>/{reddit.jsonl, x.jsonl, manifest.json}
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Iterable

from rp_common import (
    DATA_ROOT,
    Manifest,
    get_logger,
    load_config,
    new_snapshot_id,
    set_latest,
    stage_dir,
    write_manifest,
)

log = get_logger("ingestion")
REPO_ROOT = Path(os.environ.get("REPO_ROOT", "/app"))


# --------------------------------------------------------------------------- Reddit
def reddit_credentials() -> dict[str, str] | None:
    cid, secret = os.environ.get("REDDIT_CLIENT_ID"), os.environ.get("REDDIT_CLIENT_SECRET")
    if cid and secret:
        return {
            "client_id": cid,
            "client_secret": secret,
            "user_agent": os.environ.get("REDDIT_USER_AGENT", "researchpulse/0.2 (AC215 course project)"),
        }
    return None


def _submission_to_row(s, kind: str = "post", query: str | None = None) -> dict:
    return {
        "id": s.name,  # fullname e.g. t3_abc123 (stable, used for dedup across runs)
        "kind": kind,
        "subreddit": str(s.subreddit),
        "title": s.title,
        "selftext": s.selftext or "",
        "author": str(s.author) if s.author else None,
        "created_utc": s.created_utc,
        "score": s.score,
        "num_comments": s.num_comments,
        "url": s.url,
        "permalink": f"https://www.reddit.com{s.permalink}",
        "search_query": query,
        "synthetic": False,
    }


def collect_reddit(cfg: dict, creds: dict) -> Iterable[dict]:
    import praw  # imported lazily so sample mode needs no network libs

    reddit = praw.Reddit(**creds, check_for_async=False)
    reddit.read_only = True
    n_comments = cfg.get("comments_per_post", 0)
    for sub in cfg["subreddits"]:
        t0, n = time.time(), 0
        try:
            for s in reddit.subreddit(sub).new(limit=cfg["posts_per_subreddit"]):
                yield _submission_to_row(s)
                n += 1
                if n_comments:
                    s.comment_sort = "top"
                    s.comments.replace_more(limit=0)
                    for c in s.comments[:n_comments]:
                        yield {
                            "id": c.name,
                            "kind": "comment",
                            "parent_id": s.name,
                            "subreddit": sub,
                            "title": "",
                            "selftext": c.body,
                            "author": str(c.author) if c.author else None,
                            "created_utc": c.created_utc,
                            "score": c.score,
                            "num_comments": 0,
                            "url": f"https://www.reddit.com{c.permalink}",
                            "synthetic": False,
                        }
        except Exception as e:  # one bad subreddit must not kill the run
            log.warning("subreddit r/%s failed: %s", sub, e)
        log.info("r/%s: %d posts in %.1fs", sub, n, time.time() - t0)
    subs = "+".join(cfg["subreddits"])
    for q in cfg.get("search_queries", []):
        n = 0
        for s in reddit.subreddit(subs).search(q, sort="new", time_filter="month", limit=cfg["search_limit"]):
            yield _submission_to_row(s, query=q)
            n += 1
        log.info("search %r: %d posts", q, n)


# --------------------------------------------------------------------------- X
def collect_x(cfg: dict, token: str) -> Iterable[dict]:
    import tweepy

    client = tweepy.Client(bearer_token=token, wait_on_rate_limit=True)
    fields = ["created_at", "public_metrics", "lang", "author_id", "entities"]
    queries = list(cfg.get("queries", []))
    if cfg.get("accounts"):
        queries.append("(" + " OR ".join(f"from:{a}" for a in cfg["accounts"]) + ") -is:retweet")
    for q in queries:
        resp = client.search_recent_tweets(query=q, max_results=cfg["max_results"], tweet_fields=fields)
        for t in resp.data or []:
            yield {
                "id": str(t.id),
                "text": t.text,
                "author_id": str(t.author_id),
                "created_at": t.created_at.isoformat(),
                "public_metrics": t.public_metrics,
                "lang": t.lang,
                "query": q,
                "synthetic": False,
            }
        log.info("X query %r: %d tweets", q[:60], len(resp.data or []))


# --------------------------------------------------------------------------- Hacker News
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


def collect_hn(cfg: dict) -> Iterable[dict]:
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


# --------------------------------------------------------------------------- helpers
def read_sample(path: str) -> list[dict]:
    p = REPO_ROOT / path
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: Iterable[dict], path: Path) -> int:
    seen, n = set(), 0
    with open(path, "w") as f:
        for r in rows:
            if r["id"] in seen:
                continue
            seen.add(r["id"])
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def main() -> None:
    cfg = load_config()["ingestion"]
    mode = os.environ.get("INGESTION_MODE", cfg["mode"])
    snapshot_id = os.environ.get("SNAPSHOT_ID") or new_snapshot_id()
    out_dir = stage_dir("raw", snapshot_id)
    log.info("snapshot_id=%s mode=%s data_root=%s", snapshot_id, mode, DATA_ROOT)
    m = Manifest(snapshot_id=snapshot_id, stage="raw", params={"mode": mode, **cfg})

    # which real sources can we use?
    real = {}
    if mode != "sample":
        creds = reddit_credentials()
        if creds:
            real["reddit"] = lambda: collect_reddit(cfg["reddit"], creds)
        else:
            log.info("Reddit: REDDIT_CLIENT_ID/SECRET not set -> skipped")
        token = os.environ.get("X_BEARER_TOKEN")
        if token:
            real["x"] = lambda: collect_x(cfg["x"], token)
        else:
            log.info("X: X_BEARER_TOKEN not set -> skipped")
        if cfg.get("hackernews", {}).get("enabled"):
            real["hn"] = lambda: collect_hn(cfg["hackernews"])

    sources, total = {}, 0
    for name, collect in real.items():
        try:
            n = write_jsonl(collect(), out_dir / f"{name}.jsonl")
        except Exception as e:  # noqa: BLE001 - one failing source must not kill the run
            log.error("%s collection failed: %s", name, e)
            if mode == "api":
                raise
            continue
        m.add_file(out_dir / f"{name}.jsonl", rows=n)
        sources[name] = "api"
        total += n
        log.info("%s: wrote %d rows", name, n)

    if total == 0:
        if mode == "api":
            raise SystemExit("INGESTION_MODE=api but no real source returned data")
        log.info("no real data collected -> using bundled SYNTHETIC sample files")
        for name in ("reddit", "x"):
            n = write_jsonl(read_sample(cfg["sample_files"][name]), out_dir / f"{name}.jsonl")
            m.add_file(out_dir / f"{name}.jsonl", rows=n)
            sources[name] = "sample"
            log.info("%s (sample): wrote %d rows", name, n)

    m.params["sources"] = sources
    m.metrics = {f["name"]: f["rows"] for f in m.files}
    write_manifest(m)
    set_latest("raw", snapshot_id)
    log.info("done. raw snapshot %s sources=%s -> %s", snapshot_id, sources, out_dir)


if __name__ == "__main__":
    main()
