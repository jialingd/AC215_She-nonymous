"""Write a small snapshot to a folder, so a real api process can serve it to the frontend E2E tests.

It starts from the snapshot the api's own tests use (write_snapshot in tests/conftest.py: 3 topics, 4 days of
topic_daily, 5 posts, an empty knowledge base, so /explain returns the template answer and /search an empty list
without ChromaDB, the bucket or Gemini). That snapshot only has the fields the api reads; the frontend also renders
fields the api passes through unchanged from trends.json and topics.json (rank, sparkline, rule score, platforms,
communities, ...), so they are added here with the same names and types the pipeline writes. It also adds
trends/<sid>/hot.json (the "Hot right now" panel), in the shape trends/hot.py writes.

    cd src/api-service && uv run --locked --with pytest python tests/e2e_fixture.py /tmp/rp-e2e-data

Used by scripts/e2e.sh (`just e2e` and the e2e job in .github/workflows/ci.yml).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from conftest import SID, write_snapshot  # noqa: E402


def complete_for_frontend(root: Path) -> None:
    """Add the display fields of trends.json / topics.json that the frontend renders."""
    topics_path = root / "topics" / SID / "topics.json"
    trends_path = root / "trends" / SID / "trends.json"
    topics = json.loads(topics_path.read_text())
    trends = json.loads(trends_path.read_text())
    meta = {t["topic_id"]: t for t in topics}

    for t in topics:
        t.setdefault("size", 3 + 2 * max(t["topic_id"], 0))
        t.setdefault("platforms", {"arxiv": 2, "hn": 1})
        t.setdefault("communities", {"cs.CL": 2, "hn/research": 1})
        t.setdefault("arxiv_ids", {})

    for rank, t in enumerate(trends["topics"], start=1):
        m = meta.get(t["topic_id"], {})
        t.setdefault("rank", rank)
        t.setdefault("label", m.get("label", f"topic {t['topic_id']}"))
        t.setdefault("keywords", m.get("keywords", []))
        t.setdefault("confidence", t.get("p_grow"))
        t.setdefault("rule_score", round(0.5 - 0.1 * rank, 2))
        t.setdefault("sparkline_28d", [(i * (t["topic_id"] + 2)) % 7 for i in range(28)])
    trends.setdefault("asof", "2026-10-19")
    trends.setdefault("model_version", "e2e-fixture")
    trends.setdefault("snapshot_id", SID)
    trends.setdefault("platforms", {"arxiv": 2, "hn": 3})

    topics_path.write_text(json.dumps(topics))
    trends_path.write_text(json.dumps(trends))
    (root / "trends" / SID / "hot.json").write_text(json.dumps(hot_list()))


def hot_list() -> dict:
    """A small hot.json: two discussion topics, with every kind of line the panel renders (HN stories, a Hugging
    Face article, further reading, the "vs usual" badge)."""
    def card(post_id, platform, community, title, score):
        return {"post_id": post_id, "platform": platform, "community": community, "title": title, "score": score,
                "url": f"https://example.org/{post_id.replace(':', '/')}", "created_at": "2026-10-03T00:00:00+00:00"}

    return {"version": "hot-v1", "asof": "2026-10-04", "window_days": 7, "n_topics": 2,
            "params": {"n_topics": 300, "hf_weight": 2.0, "max_per_author_day_topic": 2,
                       "reading_min_similarity": 0.7, "reading_days": 60},
            "topics": [
                {"hot_topic_id": 1, "label": "vlm / phone / edge", "heat": 3.4, "hn_heat": 1.6, "hf_heat": 1.8,
                 "hn_stories": 2, "hf_articles": 1, "authors": 3, "vs_usual": 4.0,
                 "stories": [card("hn:1", "hn", "hn/research", "Show HN: tiny VLM on a phone", 120),
                             card("hn:2", "hn", "hn/web", "VLMs at the edge", 15)],
                 "articles": [card("hf:article:ada/small-vlm", "hf_article", "hf/community", "A small VLM, step by step", 9)],
                 "further_reading": [{**card("hf:article:org/edge-guide", "hf_article", "hf/org", "Edge deployment guide", 30),
                                      "similarity": 0.74}]},
                {"hot_topic_id": 0, "label": "chips / export", "heat": 0.9, "hn_heat": 0.9, "hf_heat": 0.0,
                 "hn_stories": 1, "hf_articles": 0, "authors": 1, "vs_usual": None,
                 "stories": [card("hn:7", "hn", "hn/web", "New export rules for AI chips", 80)],
                 "articles": [], "further_reading": []},
            ],
            "counts": {"docs": 3, "hn_in_window": 3, "hn_notable_in_window": 3, "hf_in_window": 1,
                       "hf_not_counted_burst_limit": 0}}


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rp-e2e-data")
    root.mkdir(parents=True, exist_ok=True)
    write_snapshot(root)
    complete_for_frontend(root)
    print(f"e2e snapshot written to {root}")
