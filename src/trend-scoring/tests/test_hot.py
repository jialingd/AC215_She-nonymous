# Tests trends.hot (the discussion hot list written to trends/<sid>/hot.json).
# Synthetic posts with hand-made embeddings: three well separated directions = three topics. No files, no network.
# Run only this file: just test -k test_hot   (no Docker: just test-local -k test_hot)
"""Discussion hot list: topics of HN + Hugging Face articles ranked by the last 7 days' heat."""
import logging

import numpy as np
import pandas as pd

from trends import hot

ASOF = pd.Timestamp("2026-11-20", tz="UTC")
AXES = {"agents": 0, "robots": 1, "policy": 2}
WORDS = {"agents": "coding agents", "robots": "robot learning", "policy": "ai regulation"}
# min_items 1: these tests are about heat, limits and reading; the default (3) has its own test below
CFG = {"min_docs_per_topic": 5, "n_topics": 3, "baseline_weeks": 2, "min_items": 1}


def make(rows):
    """rows: (topic, platform, days before ASOF, score, extra dict) -> (docs, embeddings)."""
    rng = np.random.default_rng(0)
    docs, emb = [], []
    for i, (topic, platform, age, score, extra) in enumerate(rows):
        v = rng.normal(0, 0.02, 8)
        v[AXES[topic]] += 1.0
        emb.append(v)
        docs.append({"post_id": f"{platform}:{i}", "platform": platform,
                     "community": "hackernews" if platform == "hn" else "hf/community",
                     "created_at": ASOF - pd.Timedelta(days=age) + pd.Timedelta(hours=10),
                     "title": f"{WORDS[topic]} story number {i}", "score": score, "points_pct": 0.9,
                     "sample_weight": 1.0, "author_hash": f"author{i}", "url": f"https://example.org/{i}", **extra})
    return pd.DataFrame(docs), np.array(emb, dtype=np.float32)


def history(n=8, age=30):
    """Old posts so every topic exists: n per topic, outside the window."""
    return [(t, "hn", age + i, 10, {}) for t in AXES for i in range(n)]


def topic_of(payload, word):
    return next(t for t in payload["topics"] if word in t["label"])


# The topic with the most notable HN stories in the window is first; posts outside the window do not count.
def test_ranks_topics_by_heat_in_the_window():
    rows = history() + [("agents", "hn", a, 100, {}) for a in (0, 1, 2, 6)] + [("robots", "hn", 3, 50, {})] \
        + [("policy", "hn", 7, 500, {})]  # 7 days before the as-of day = just outside a 7-day window
    payload = hot.build_hot(*make(rows), ASOF, CFG)
    assert payload["asof"] == "2026-11-20" and payload["n_topics"] == 3
    assert [t["hn_stories"] for t in payload["topics"]] == [4, 1]  # policy has no heat in the window: not listed
    first = payload["topics"][0]
    assert "agents" in first["label"] and first["heat"] == 3.6 and first["stories"][0]["score"] == 100
    assert len(first["stories"]) == 2 and first["authors"] == 4  # stories_per_topic: the two with the most points


# A low-tier HN story (a 20 % sample, sample_weight 5) is not "notable": it adds no heat however many there are.
def test_sampled_low_tier_stories_add_no_heat():
    rows = history() + [("robots", "hn", 1, 3, {"sample_weight": 5.0, "points_pct": 0.3}) for _ in range(6)] \
        + [("agents", "hn", 1, 80, {})]
    payload = hot.build_hot(*make(rows), ASOF, CFG)
    assert len(payload["topics"]) == 1 and "agents" in payload["topics"][0]["label"]
    assert payload["counts"]["hn_in_window"] == 7 and payload["counts"]["hn_notable_in_window"] == 1


# Hugging Face articles add hf_weight x their upvote percentile; the list still works without any article.
def test_hf_articles_add_weighted_heat():
    base = history() + [("agents", "hn", 1, 80, {})]
    without = hot.build_hot(*make(base), ASOF, CFG)
    rows = base + [("agents", "hf_article", 2, 40, {"community": "hf/blog"}),
                   ("robots", "hf_article", 40, 5, {"community": "hf/blog"})]  # older article: only sets the percentile
    payload = hot.build_hot(*make(rows), ASOF, {**CFG, "hf_weight": 2.0})
    t = topic_of(payload, "agents")
    assert without["topics"][0]["hf_articles"] == 0 and without["topics"][0]["heat"] == 0.9
    assert t["hf_articles"] == 1 and t["hf_heat"] == 2.0 and t["heat"] == 2.9  # 0.9 + 2 x percentile 1.0
    assert t["articles"][0]["platform"] == "hf_article"


# Burst limit: of one author's hf/community articles on one day in one topic only the 2 most upvoted count.
# Paid organisations (hf/org) and the main section (hf/blog) are exempt; another day or topic is not affected.
def test_burst_limit_only_for_hf_community():
    same = {"author_hash": "hackathon"}
    rows = history() + [("agents", "hf_article", 1, s, {**same, "community": "hf/community"}) for s in (9, 30, 20, 5)] \
        + [("agents", "hf_article", 2, 7, {**same, "community": "hf/community"})] \
        + [("robots", "hf_article", 1, s, {"author_hash": "nvidia", "community": "hf/org"}) for s in (9, 30, 20, 5)]
    payload = hot.build_hot(*make(rows), ASOF, CFG)
    assert topic_of(payload, "agents")["hf_articles"] == 3  # 2 of the 4 on day 1 + the one on day 2
    assert [a["score"] for a in topic_of(payload, "agents")["articles"]] == [30, 20]
    assert topic_of(payload, "robot")["hf_articles"] == 4  # exempt
    assert payload["counts"]["hf_not_counted_burst_limit"] == 2
    off = hot.build_hot(*make(rows), ASOF, {**CFG, "max_per_author_day_topic": 0})
    assert topic_of(off, "agents")["hf_articles"] == 5


# Further reading: recent Hugging Face articles close to the topic (cosine >= reading_min_similarity) that are not
# already listed as this week's articles; a far or an old article is not offered.
def test_further_reading_needs_similarity_and_recency():
    rows = history() + [("agents", "hn", 1, 80, {}),
                        ("agents", "hf_article", 20, 50, {"community": "hf/blog"}),    # close, 20 days old -> offered
                        ("agents", "hf_article", 90, 99, {"community": "hf/blog"}),    # close, too old
                        ("robots", "hf_article", 10, 70, {"community": "hf/blog"})]    # recent, other topic
    payload = hot.build_hot(*make(rows), ASOF, CFG)
    reading = topic_of(payload, "agents")["further_reading"]
    assert [r["score"] for r in reading] == [50] and reading[0]["similarity"] >= 0.7
    strict = hot.build_hot(*make(rows), ASOF, {**CFG, "reading_min_similarity": 1.01})
    assert topic_of(strict, "agents")["further_reading"] == []


# vs_usual compares the window with the topic's own earlier weeks: > 1 = hotter than usual.
def test_vs_usual_compares_with_earlier_weeks():
    rows = history() + [("agents", "hn", a, 50, {}) for a in (0, 1, 2, 3)] + [("agents", "hn", 8, 50, {})] \
        + [("robots", "hn", 1, 50, {})]
    payload = hot.build_hot(*make(rows), ASOF, CFG)
    assert topic_of(payload, "agents")["vs_usual"] == 8.0   # 4 stories now vs a mean of 0.5 per week before
    assert topic_of(payload, "robot")["vs_usual"] is None  # no heat in the two weeks before


# By default a topic needs 3 counted posts in the window: two stories, however many points they have, are not listed.
def test_default_min_items_drops_thin_topics():
    rows = history() + [("agents", "hn", a, 100, {}) for a in (0, 1, 2)] \
        + [("robots", "hn", 1, 900, {}), ("robots", "hn", 2, 800, {})]
    defaults = {k: v for k, v in CFG.items() if k != "min_items"}
    payload = hot.build_hot(*make(rows), ASOF, defaults)
    assert [t["hn_stories"] for t in payload["topics"]] == [3] and "agents" in payload["topics"][0]["label"]
    assert payload["params"]["min_items"] == 3
    assert [t["hn_stories"] for t in hot.build_hot(*make(rows), ASOF, {**defaults, "min_items": 2})["topics"]] == [3, 2]
    assert (hot.DEFAULTS["top_n"], hot.DEFAULTS["stories_per_topic"]) == (30, 2)


# Too few posts -> an empty list with a note instead of an error; top_n caps the list.
def test_small_input_and_top_n():
    docs, emb = make([("agents", "hn", 1, 5, {})])
    assert hot.build_hot(docs, emb, ASOF, CFG)["topics"] == []
    rows = history() + [(t, "hn", 1, 50, {}) for t in AXES]
    assert len(hot.build_hot(*make(rows), ASOF, {**CFG, "top_n": 2})["topics"]) == 2


# write_hot_file picks the discussion posts out of the warehouse by post_id and matches them to embeddings.npy rows.
def test_write_hot_file_from_warehouse_rows(tmp_path):
    docs, emb = make(history() + [("agents", "hn", 1, 80, {}), ("robots", "hf_article", 1, 9, {"community": "hf/blog"})])
    paper = pd.DataFrame([{**docs.iloc[0].to_dict(), "post_id": "arxiv:1", "platform": "arxiv"}])
    posts = pd.concat([paper, docs], ignore_index=True)
    all_emb = np.vstack([np.ones((1, 8), dtype=np.float32), emb])   # row order of doc_topics.parquet
    np.save(tmp_path / "embeddings.npy", all_emb)
    log = logging.getLogger("test")
    payload = hot.write_hot_file(tmp_path, posts, posts["post_id"].to_numpy(), tmp_path / "embeddings.npy", ASOF, CFG, log)
    assert (tmp_path / "hot.json").exists() and payload["counts"]["docs"] == len(docs)  # the arXiv paper is left out
    assert hot.write_hot_file(tmp_path, posts, posts["post_id"].to_numpy(), tmp_path / "missing.npy", ASOF, CFG, log) is None
    assert hot.write_hot_file(tmp_path, posts, posts["post_id"].to_numpy(), tmp_path / "embeddings.npy", ASOF,
                              {**CFG, "enabled": False}, log) is None
