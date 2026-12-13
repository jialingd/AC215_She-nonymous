"""Build the small demo snapshot that `just demo` serves (committed under demo/data/): no bucket, no credentials.

Input (--src): a local copy of ONE served snapshot in the usual DATA_ROOT layout, e.g. pulled from the bucket:
    trends/<sid>/{trends.json, topic_daily.parquet, related.json, manifest.json, monitoring.json, backtest.json}
                 + hot.json when the snapshot has one (the "Hot right now" list; snapshots since 2026-12-12)
    topics/<sid>/{topics.json, doc_topics.parquet, manifest.json}
    raw/<sid>/manifest.json, processed/<sid>/manifest.json, warehouse/posts.parquet

Output (--out, default demo/data/), the same layout:
    trends/<sid>/*            as served (rankings, daily series, related topics, backtest, monitoring, hot list)
    topics/<sid>/topics.json  as served; doc_topics.parquet only for the kept posts
    warehouse/posts.parquet   a sample of the posts: per topic the representative posts, the 10 newest (what the topic
                              page shows) and up to --per-topic more, drawn at random over the whole period (so the
                              Explore curves keep their shape); text cut to 400 characters (what the api returns);
                              no author hashes
    <stage>/LATEST + raw|processed|topics|trends manifests, for /api/meta
Left out: topics/<sid>/embeddings.npy (457 MB; post search then uses exact-phrase matching, which the api already
falls back to) and the rag index (~500 MB; the demo builds it from data/kb/raw on its first start).

    python scripts/make_demo_snapshot.py --src <folder> --sid 20261130T213629Z-2b0a21
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import pandas as pd

POST_COLS = ["post_id", "platform", "kind", "community", "created_at", "title", "text", "score", "num_comments",
             "url", "sample_weight"]
TRENDS_FILES = ["trends.json", "topic_daily.parquet", "related.json", "manifest.json", "monitoring.json",
                "backtest.json", "hot.json"]  # copied when present: hot.json is self-contained (titles, links, points)


def sample_posts(posts: pd.DataFrame, doc: pd.DataFrame, topics: list[dict], per_topic: int, newest: int,
                 seed: int) -> set[str]:
    """post_ids to keep: every representative post, the `newest` newest per topic, `per_topic` more at random."""
    keep = {pid for t in topics for pid in t.get("representative_post_ids", [])}
    p = doc.merge(posts[["post_id", "created_at"]], on="post_id")
    for _, g in p.groupby("topic_id"):
        g = g.sort_values("created_at")
        keep |= set(g["post_id"].tail(newest))
        rest = g[~g["post_id"].isin(keep)]
        keep |= set(rest["post_id"].sample(min(per_topic, len(rest)), random_state=seed))
    return keep


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", type=Path, required=True, help="local copy of one snapshot (DATA_ROOT layout)")
    ap.add_argument("--sid", required=True, help="snapshot id (topics/ and trends/ share it)")
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "demo" / "data")
    ap.add_argument("--per-topic", type=int, default=40)
    ap.add_argument("--newest", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.out.exists():
        shutil.rmtree(a.out)
    for stage in ("raw", "processed", "topics", "trends"):
        (a.out / stage / a.sid).mkdir(parents=True)
        (a.out / stage / "LATEST").write_text(a.sid)
    for f in TRENDS_FILES:
        if (a.src / "trends" / a.sid / f).exists():
            shutil.copy2(a.src / "trends" / a.sid / f, a.out / "trends" / a.sid / f)
    for stage in ("raw", "processed", "topics"):
        shutil.copy2(a.src / stage / a.sid / "manifest.json", a.out / stage / a.sid / "manifest.json")
    shutil.copy2(a.src / "topics" / a.sid / "topics.json", a.out / "topics" / a.sid / "topics.json")

    topics = json.loads((a.src / "topics" / a.sid / "topics.json").read_text())
    doc = pd.read_parquet(a.src / "topics" / a.sid / "doc_topics.parquet")
    posts = pd.read_parquet(a.src / "warehouse" / "posts.parquet")
    posts = posts[[c for c in POST_COLS if c in posts.columns]]
    keep = sample_posts(posts, doc, topics, a.per_topic, a.newest, a.seed)
    out_posts = posts[posts["post_id"].isin(keep)].copy()
    out_posts["text"] = out_posts["text"].fillna("").str.slice(0, 400)
    out_posts = out_posts.sort_values("created_at").reset_index(drop=True)
    (a.out / "warehouse").mkdir()
    out_posts.to_parquet(a.out / "warehouse" / "posts.parquet", index=False, compression="zstd")
    doc[doc["post_id"].isin(set(out_posts["post_id"]))].reset_index(drop=True).to_parquet(
        a.out / "topics" / a.sid / "doc_topics.parquet", index=False, compression="zstd")
    hot = "The hot list (hot.json) is the snapshot's own." if (a.out / "trends" / a.sid / "hot.json").exists() else (
        "The snapshot has no hot list (hot.json): the \"Hot right now\" list shows its empty state.")
    (a.out / "README.md").write_text(
        f"Demo snapshot for `just demo`, built by `scripts/make_demo_snapshot.py` from the served snapshot `{a.sid}`.\n"
        f"Rankings, daily series and related topics are complete; the posts are a sample ({len(out_posts):,} of "
        f"{len(posts):,}: per topic the representative posts, the {a.newest} newest and up to {a.per_topic} more at "
        f"random), text cut to 400 characters, without author hashes. No post embeddings (post search uses "
        f"exact-phrase matching) and no rag index (built from data/kb/raw on the demo's first start).\n\n{hot}\n")
    size = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file())
    print(f"{a.out}: {len(out_posts):,} of {len(posts):,} posts, {len(topics)} topics, {size / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
