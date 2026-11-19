"""Write a small snapshot to a folder, so a real api process can serve it to the frontend E2E tests.

It starts from the snapshot the api's own tests use (write_snapshot in tests/conftest.py: 3 topics, 4 days of
topic_daily, 5 posts, an empty knowledge base, so /explain returns the template answer and /search an empty list
without ChromaDB, the bucket or Gemini). That snapshot only has the fields the api reads; the frontend also renders
fields the api passes through unchanged from trends.json and topics.json (rank, sparkline, rule score, platforms,
communities, ...), so they are added here with the same names and types the pipeline writes.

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


if __name__ == "__main__":
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rp-e2e-data")
    root.mkdir(parents=True, exist_ok=True)
    write_snapshot(root)
    complete_for_frontend(root)
    print(f"e2e snapshot written to {root}")
