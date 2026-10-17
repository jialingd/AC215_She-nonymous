"""Offline smoke test: replaces the HTTP layer with canned fixture responses (no network)
and exercises collect -> paginate/window -> write -> manifest -> normalize preview.
Field shapes in the fixtures mirror a real run from 2026-10-16.

Run:  python3 tests/test_offline_smoke.py
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import sys
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
HF_DIR = HERE.parent
sys.path.insert(0, str(HF_DIR))

TMP_DATA = HF_DIR / "_tmp_test_data"
shutil.rmtree(TMP_DATA, ignore_errors=True)
os.environ["DATA_ROOT"] = str(TMP_DATA)

import collect  # noqa: E402


def iso(days_ago: float) -> str:
    t = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=days_ago)
    return t.strftime("%Y-%m-%dT%H:%M:%S.000Z")


PAPER = {
    "paper": {
        "id": "2610.12345",
        "title": "Scaling Test-Time Compute for Reasoning",
        "summary": "We study test-time compute scaling ...",
        "authors": [{"name": "A. Researcher"}, {"name": "B. Student"}],
        "upvotes": 42,
        "submittedOnDailyAt": iso(1),
        "publishedAt": iso(9),
        "ai_keywords": ["test-time compute", "reasoning"],
        "githubRepo": "https://github.com/someorg/ttc",
        "githubStars": 120,
        "organization": {"name": "someorg"},
    },
    "numComments": 3,
}
MODEL_NEW = {"id": "someorg/cool-moe", "author": "someorg", "pipeline_tag": "text-generation",
             "tags": ["text-generation"], "downloads": 10, "likes": 2, "createdAt": iso(0.5)}
MODEL_NEW2 = {"id": "other/fresh-model", "author": "other", "createdAt": iso(1.5)}
MODEL_OLD = {"id": "old/ancient-model", "author": "old", "createdAt": iso(30)}
SPACE = {"id": "u/demo", "author": "u", "sdk": "gradio", "title": "MoE demo",
         "ai_short_description": "Chat with a MoE model, see arxiv 2610.12345", "createdAt": iso(0.2)}


def fake_get_page(url, retries=3, timeout=30):
    parsed = urllib.parse.urlparse(url)
    q = urllib.parse.parse_qs(parsed.query)
    path = parsed.path
    if path == "/api/daily_papers":
        return [PAPER], None
    if path == "/api/papers/search":
        return [], None
    if path == "/api/models" and q.get("search") == ["LLM"]:
        if "cursor" not in q:  # page 1 -> link to page 2
            return [MODEL_NEW], url + "&cursor=p2"
        return [MODEL_NEW2, MODEL_OLD], url + "&cursor=p3"  # MODEL_OLD ends the window
    if path == "/api/models" and q.get("filter") == ["text-generation"]:
        return [MODEL_NEW], None  # same model as the LLM search -> matched_queries has both
    if path == "/api/spaces" and q.get("search") == ["LLM"]:
        return [SPACE], None
    if path == "/api/trending":
        return {"recentlyTrending": [{"repoData": {"id": f"trend/{q['type'][0]}", "author": "trend"}}]}, None
    return [], None


def main() -> None:
    collect.papers.get_json = lambda path, params=None, **kw: fake_get_page(path)[0]
    collect.artifacts.get_page = fake_get_page
    collect.artifacts.get_json = lambda path, params=None, **kw: fake_get_page(
        "https://huggingface.co" + path + "?" + urllib.parse.urlencode(params or {}))[0]

    cfg = collect.load_config(None)["huggingface"]
    cfg["daily_papers"]["days_back"] = 1
    collected = collect.run(cfg, "test-snapshot", normalize_preview=True)

    checks = 0
    assert collected["daily_papers"] == 1, collected; checks += 1
    # page 1 + page 2 followed, MODEL_OLD outside window dropped, + 1 trending
    assert collected["models"] == 3, collected; checks += 1
    assert collected["spaces"] == 2, collected; checks += 1
    raw_dir = TMP_DATA / "raw" / "test-snapshot"
    manifest = json.loads((raw_dir / "manifest.json").read_text())
    assert manifest["snapshot_id"] == "test-snapshot"; checks += 1
    assert "truncated_queries" in manifest["metrics"]; checks += 1

    models = {r["id"]: r for r in map(json.loads, open(raw_dir / "models.jsonl"))}
    assert models["someorg/cool-moe"]["matched_queries"] == ["LLM", "tag:text-generation"]; checks += 1

    paper = json.loads(open(raw_dir / "daily_papers.jsonl").readline())
    assert paper["submitted_at"] == PAPER["paper"]["submittedOnDailyAt"]; checks += 1
    assert paper["ai_keywords"] == ["test-time compute", "reasoning"]; checks += 1
    assert paper["raw"] == PAPER; checks += 1

    preview = [json.loads(l) for l in open(TMP_DATA / "processed_preview" / "test-snapshot" / "posts_preview.jsonl")]
    p = next(r for r in preview if r["kind"] == "paper")
    assert p["created_at"] == PAPER["paper"]["submittedOnDailyAt"]; checks += 1
    assert p["github_urls"] == ["https://github.com/someorg/ttc"]; checks += 1
    s = next(r for r in preview if r["post_id"] == "huggingface:space:u/demo")
    assert "MoE demo" in s["text"] and s["arxiv_ids"] == ["2610.12345"]; checks += 1

    shutil.rmtree(TMP_DATA, ignore_errors=True)
    print(f"OK: offline smoke test passed ({checks} checks)")


if __name__ == "__main__":
    main()
