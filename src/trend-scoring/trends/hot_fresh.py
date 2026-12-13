"""The hot list on fresh posts: `python -m trends.hot_fresh`, every night after ingestion (trends image).

Why: hot.json of a trends snapshot is built from the warehouse, which holds a post 7 days after it was written (the
forecast needs settled counts), and it is only rebuilt when the model is retrained. So "Hot right now" was 7 to 14
days old. The discussion of this week does not need settled counts, only today's points.

    fresh/<id>/posts.jsonl + embeddings.npy   the last days of Hacker News stories and Hugging Face articles, fetched
                                              today with today's points (ingestion/fresh.py, same AI/ML filter)
    trends/<sid>/hot_model.npz                the topics of the served hot list: centroids + usual weekly heat
 -> hot/<id>/hot.json                         the same list as trends/<sid>/hot.json (same code: trends/hot.py), as of
                                              today; + fresh, generated_at, trends_snapshot, fresh_snapshot
    hot/<id>/manifest.json, hot/LATEST

The api serves hot/LATEST while it belongs to the trends snapshot it serves and is newer than that snapshot's own
hot.json, otherwise the snapshot's list (api/hot.py). The topics are the ones fitted at the last retrain: a fresh
post joins the nearest one; a subject that did not exist a week ago lands in the closest older topic until the next
retrain. Labels come from this week's titles, so they follow the news.

Never fails the night: nothing to score (no fresh feed, a snapshot from before hot_model.npz, another embedding
model) -> a WARNING and exit code 0, the api keeps the list it has. Exit code 1 only for an unexpected error.
"""

from __future__ import annotations

import hashlib
import json
import sys

import numpy as np
import pandas as pd
from rp_common import DATA_ROOT, Manifest, get_logger, load_config, remote, set_latest, stage_dir, write_manifest

from trends.hot import MODEL_FILE, NEEDED, build_hot, settings

log = get_logger("hot_fresh")
STAGE, FEED = "hot", "fresh"


def _latest(stage: str) -> str | None:
    remote.pull_latest(stage)
    p = DATA_ROOT / stage / "LATEST"
    return p.read_text().strip() if p.exists() else None


def load_feed(feed_id: str) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """fresh/<id>: the posts (one JSON object per line), their embeddings (same order) and the feed's manifest."""
    d = DATA_ROOT / FEED / feed_id
    rows = [json.loads(line) for line in (d / "posts.jsonl").read_text().splitlines() if line.strip()]
    docs = pd.DataFrame(rows)
    emb = np.load(d / "embeddings.npy")
    if len(docs) != emb.shape[0]:
        raise ValueError(f"fresh/{feed_id}: {len(docs)} posts but {emb.shape[0]} embeddings")
    manifest = json.loads((d / "manifest.json").read_text()) if (d / "manifest.json").exists() else {}
    return docs, emb, manifest


def to_docs(feed: pd.DataFrame) -> pd.DataFrame:
    """The columns trends/hot.py needs. The feed carries the author's name as the sources give it (like raw/); here
    it only becomes a key for the per-author burst limit and is never written."""
    docs = feed.copy()
    author = docs["author"] if "author" in docs else pd.Series([None] * len(docs))
    # a missing author is None or NaN (pandas): only a real name becomes a key
    docs["author_hash"] = [hashlib.sha256(a.encode()).hexdigest()[:16] if isinstance(a, str) and a else None
                           for a in author]
    for col in NEEDED:
        if col not in docs:
            docs[col] = None
    # the two sources write ISO timestamps in different spellings (+00:00, .000Z): parse each one on its own
    docs["created_at"] = pd.to_datetime(docs["created_at"], utc=True, format="ISO8601")
    return docs[NEEDED]


def run(cfg: dict | None = None) -> dict:
    """Score the newest fresh feed against the served snapshot's hot topics. Returns {"status": ..., ...}."""
    c = settings(cfg if cfg is not None else (load_config().get("trends") or {}).get("hot"))
    if not c["enabled"]:
        return {"status": "disabled"}
    sid, feed_id = _latest("trends"), _latest(FEED)
    if not sid or not feed_id:
        log.warning("nothing to score: trends/LATEST=%s fresh/LATEST=%s", sid, feed_id)
        return {"status": "no_input"}
    try:
        remote.pull(f"trends/{sid}/{MODEL_FILE}", f"{FEED}/{feed_id}")
    except Exception as e:  # noqa: BLE001 - the bucket is unreachable or a file is missing: keep the list we have
        log.warning("could not pull the hot model or the fresh feed (%s: %s)", type(e).__name__, e)
    model_path = DATA_ROOT / "trends" / sid / MODEL_FILE
    if not model_path.exists():
        log.warning("trends/%s has no %s (a snapshot from before the fresh list) -> the api keeps its own hot.json "
                    "until the next retrain", sid, MODEL_FILE)
        return {"status": "no_model", "trends_snapshot": sid}
    if not (DATA_ROOT / FEED / feed_id / "posts.jsonl").exists():
        log.warning("fresh/%s has no posts.jsonl -> nothing to score", feed_id)
        return {"status": "no_input", "trends_snapshot": sid}
    feed, emb, feed_manifest = load_feed(feed_id)
    with np.load(model_path) as z:
        centroids, usual = z["centroids"], z["usual"]
    if emb.ndim != 2 or emb.shape[1] != centroids.shape[1]:
        log.warning("fresh embeddings have %s dimensions, the hot topics %d (another embedding model?) -> not scored",
                    emb.shape[1:] or 0, centroids.shape[1])
        return {"status": "model_mismatch", "trends_snapshot": sid}
    asof = pd.Timestamp((feed_manifest.get("params") or {}).get("asof") or pd.Timestamp.now(tz="UTC").date())
    manifest = Manifest(snapshot_id=feed_id, stage=STAGE, params={**c, "trends_snapshot": sid, "asof": str(asof.date())})
    payload = build_hot(to_docs(feed), emb, asof, c, centroids=centroids, usual=usual)
    payload.update(fresh=True, generated_at=manifest.created_at, trends_snapshot=sid, fresh_snapshot=feed_id)
    out_dir = stage_dir(STAGE, feed_id)
    (out_dir / "hot.json").write_text(json.dumps(payload, indent=2))
    manifest.add_file(out_dir / "hot.json", rows=len(payload["topics"]))
    for stage, parent in (("trends", sid), (FEED, feed_id)):
        manifest.parents.append({"stage": stage, "snapshot_id": parent, "files": {}})
    manifest.metrics = {"topics": len(payload["topics"]), **(payload.get("counts") or {})}
    write_manifest(manifest)
    set_latest(STAGE, feed_id)
    remote.push(f"{STAGE}/{feed_id}", f"{STAGE}/LATEST")
    log.info("hot/%s: %d hot topics as of %s from %d fresh posts (topics of trends/%s; %s)", feed_id,
             len(payload["topics"]), payload["asof"], len(feed), sid, payload.get("counts") or payload.get("note"))
    return {"status": "written", "trends_snapshot": sid, "fresh_snapshot": feed_id, "asof": payload["asof"],
            "topics": len(payload["topics"])}


def main() -> int:
    try:
        run()
    except Exception as e:  # noqa: BLE001 - reported as a failed step; the api keeps serving the list it has
        log.exception("fresh hot list failed: %s", e)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
