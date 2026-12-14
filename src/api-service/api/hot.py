"""Discussion hot list endpoints (the lists on the right of the two list screens, components/HotRail.jsx).

    GET /api/hot              hot topics of the last 7 days (trends/hot.py: HN + Hugging Face articles, clustered
                              on their own, ranked by heat). Two files can hold it, the newer one is served:
                                hot/<id>/hot.json        the daily list on fresh posts (trends/hot_fresh.py, nightly)
                                trends/<sid>/hot.json    the list of the trends snapshot (written at each retrain)
    GET /api/hot/hf-trending  Hugging Face's own "Trending" list of community articles (the sidebar of
                              huggingface.co/blog), fetched from huggingface.co and cached in memory

Both describe what is being discussed now; neither is a prediction (that is /api/trends).

/api/hot is batch data like every other pipeline output. The snapshot's file is read once per trends snapshot. The
daily file is looked for every FRESH_EVERY seconds (hot/LATEST is the one object that changes) and used only when
it was scored against the trends snapshot being served (`trends_snapshot`) and is not older than the snapshot's own
list; anything else (no daily file yet, a file left from the previous model, a broken or unreachable file) falls
back to the snapshot's list without an error. The response says which one it is: `fresh: true` + `generated_at`.
A snapshot made before the hot list existed has no hot.json; the endpoint then answers 200 with
`available: false` and an empty list, so the list shows its empty state instead of an error.

/api/hot/hf-trending is the one place where the api reads an external site at request time. The ranking is
Hugging Face's, not ours, and changes during the day, so it is not a pipeline output. To keep the page fast and
polite to the site: one request to GET https://huggingface.co/api/blog per HF_TRENDING_TTL seconds (default 1 h)
per instance, 6 s timeout; if the request fails the previous list is served with `stale: true`, or an empty list
with `error` when there is none yet. The endpoint is public and undocumented (response shape checked 2026-11-30:
`communityBlogPosts` = the trending community articles); if it changes, the list shows its empty state.

The module imports api.main lazily (inside functions): main.py includes this router at its end, and the tests
replace api.main.DATA_ROOT, which must be read at call time.
"""

from __future__ import annotations

import json
import os
import time

import httpx
from fastapi import APIRouter, Query

router = APIRouter()

HF_BLOG_API = "https://huggingface.co/api/blog"
FRESH_EVERY = 300  # seconds between two looks at hot/LATEST (the daily list changes once a night)
_HOT: dict = {"sid": None, "payload": None, "checked": 0.0}
_FRESH: dict = {"id": None, "payload": None, "checked": 0.0}
_HF: dict = {"at": 0.0, "items": None, "fetched_at": None}


def reset_caches() -> None:
    _HOT.update(sid=None, payload=None, checked=0.0)
    _FRESH.update(id=None, payload=None, checked=0.0)
    _HF.update(at=0.0, items=None, fetched_at=None)


def hot_payload(sid: str) -> dict | None:
    """trends/<sid>/hot.json or None. A missing file is looked for again at most once a minute."""
    from api import main as m

    if _HOT["sid"] == sid and (_HOT["payload"] is not None or time.time() - _HOT["checked"] < 60):
        return _HOT["payload"]
    rel = f"trends/{sid}/hot.json"
    try:
        m.remote.pull(rel)
    except Exception as e:  # noqa: BLE001 - bucket unreachable or no such file: no hot list for now
        m.log.warning("could not pull %s (%s)", rel, e)
    payload, path = None, m.DATA_ROOT / rel
    if path.exists():
        try:
            payload = json.loads(path.read_text())
        except ValueError as e:
            m.log.warning("%s is not valid JSON (%s)", rel, e)
    _HOT.update(sid=sid, payload=payload, checked=time.time())
    return payload


def fresh_payload(sid: str) -> dict | None:
    """The daily list (hot/LATEST -> hot/<id>/hot.json) if it was scored against trends snapshot `sid`, else None.

    Never raises: this list is an extra on top of the snapshot's own, so any problem means "no daily list for now".
    """
    from api import main as m

    if time.time() - _FRESH["checked"] >= FRESH_EVERY:
        _FRESH["checked"] = time.time()
        try:
            m.remote.pull("hot/LATEST")
            pointer = m.DATA_ROOT / "hot" / "LATEST"
            fid = pointer.read_text().strip() if pointer.exists() else None
            if fid and fid != _FRESH["id"]:
                rel = f"hot/{fid}/hot.json"
                m.remote.pull(rel)
                payload = json.loads((m.DATA_ROOT / rel).read_text())
                if not isinstance(payload, dict) or not isinstance(payload.get("topics"), list):
                    raise ValueError("not a hot list")
                _FRESH.update(id=fid, payload=payload)
        except Exception as e:  # noqa: BLE001 - keep the list already in memory (or none)
            m.log.warning("could not read the daily hot list (%s)", e)
    payload = _FRESH["payload"]
    return payload if payload is not None and payload.get("trends_snapshot") == sid else None


@router.get("/api/hot")
def hot_topics(limit: int = Query(10, ge=1, le=50)):
    from api import main as m

    sid = m.latest("trends")
    payload, fresh = hot_payload(sid), fresh_payload(sid)
    # ISO dates compare as text. A daily list older than the snapshot's own can only be a leftover (the night
    # before a retrain that already saw newer data), so the snapshot's list wins then.
    if fresh is not None and (payload is None or str(fresh.get("asof") or "") >= str(payload.get("asof") or "")):
        payload = fresh
    if payload is None:
        return {"available": False, "snapshot_id": sid, "topics": [],
                "note": "this trends snapshot has no hot list (hot.json): rerun the trends stage"}
    return {**payload, "available": True, "snapshot_id": sid, "topics": payload.get("topics", [])[:limit]}


def fetch_hf_blog() -> dict:
    """One GET of the Hugging Face blog list (raises on any failure). Separate function so tests replace it."""
    r = httpx.get(HF_BLOG_API, timeout=6, headers={"User-Agent": "researchpulse (AC215 course project)",
                                                   "Accept": "application/json"})
    r.raise_for_status()
    return r.json()


def trending_item(item: dict) -> dict | None:
    url, title = item.get("url") or "", item.get("title") or ""
    if not url or not title:
        return None
    authors = item.get("authorsData") or []
    a = authors[0] if authors and isinstance(authors[0], dict) else {}
    return {"title": title, "url": f"https://huggingface.co{url}", "author": a.get("name") or a.get("fullname"),
            "author_type": a.get("type"), "author_plan": a.get("plan") if a.get("type") == "org" else None,
            "upvotes": int(item.get("upvotes") or 0), "upvotes_7d": int(item.get("upvotes7d") or 0),
            "published_at": item.get("publishedAt")}


@router.get("/api/hot/hf-trending")
def hf_trending(limit: int = Query(5, ge=1, le=20)):
    from api import main as m

    ttl = float(os.environ.get("HF_TRENDING_TTL", "3600"))
    now = time.time()
    if _HF["items"] is not None and now - _HF["at"] < ttl:
        return {"source": HF_BLOG_API, "fetched_at": _HF["fetched_at"], "stale": False, "articles": _HF["items"][:limit]}
    try:
        data = fetch_hf_blog()
        items = [x for x in map(trending_item, data.get("communityBlogPosts") or []) if x]
        if not items:
            raise ValueError("no communityBlogPosts in the response")
    except Exception as e:  # noqa: BLE001 - an external site must never break the dashboard
        m.log.warning("Hugging Face trending list not refreshed (%s: %s)", type(e).__name__, e)
        _HF["at"] = now - ttl + 300  # try again in 5 minutes, not on every request
        if _HF["items"] is not None:
            return {"source": HF_BLOG_API, "fetched_at": _HF["fetched_at"], "stale": True,
                    "articles": _HF["items"][:limit]}
        return {"source": HF_BLOG_API, "fetched_at": None, "stale": False, "articles": [], "error": type(e).__name__}
    _HF.update(at=now, items=items, fetched_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)))
    return {"source": HF_BLOG_API, "fetched_at": _HF["fetched_at"], "stale": False, "articles": items[:limit]}
