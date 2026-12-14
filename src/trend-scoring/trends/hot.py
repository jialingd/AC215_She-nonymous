"""Discussion hot list: what Hacker News (and, to a smaller part, Hugging Face articles) talked about in the last
7 days. Written by the trends stage to trends/<snapshot_id>/hot.json and served by GET /api/hot.

This is a description, not a prediction: no label, no model, no backtest. The LSTM ranking (trends.json) answers
"which research topic will grow"; this list answers "what is the community discussing now".

TOPICS. The pipeline's topics are fitted on a sample that is mostly arXiv, so discussion collapses into a few
broad topics there (one held 24 % of all HN stories, and only ~26 topics had 5 or more HN stories in a week). The
hot list therefore clusters the discussion posts on their own: HN stories + Hugging Face articles, k-means on
the topic model's MiniLM embeddings (L2-normalised, so it is cosine k-means), `n_topics` clusters. Labels are the
top c-TF-IDF terms of the titles. These topic ids are local to hot.json and unrelated to topics.json.
(k-means puts every post in a cluster, so some clusters are mixed; BERTopic and LLM labels are the next step.)

HEAT of a topic in the window (the `window_days` days ending at the as-of day):

    heat = sum of points_pct over the notable HN stories
         + hf_weight * sum of the upvote percentile over the Hugging Face articles

  * notable HN story = mid or high popularity tier (sample_weight == 1): the top 25 % of its day by points. The
    low tier is a 20 % sample with weight 5; counting it would let one unpopular story look like five posts.
    points_pct is the story's percentile among all stories of its day, so a front-page story counts ~1.
  * Hugging Face article: its upvote percentile among all collected articles (0..1), times `hf_weight` (2).
  * Burst limit: of one author's articles in the community section (community == "hf/community") at most
    `max_per_author_day_topic` (2) per day and topic count, the most upvoted ones. Main-section articles (hf/blog)
    and organisations with a paid plan (hf/org) are exempt.

LISTED are the `top_n` (30) hottest topics that have at least `min_items` (3) counted posts in the window (notable HN
stories + Hugging Face articles): a single viral story is a post, not a topic. On the 2026-12-01 snapshot 141 topics
had some heat in the week, but only 28 had 3 or more stories, 52 had 2 or more, and 89 had exactly one.

FURTHER READING of a hot topic: Hugging Face articles of the last `reading_days` days whose embedding has a cosine
of at least `reading_min_similarity` (0.7) with the topic centroid. Below that nothing is shown: a generic article
is "somewhat similar" (0.5-0.65) to every topic.

The functions take plain frames / arrays (docs + their embeddings), not the warehouse: the same code can rank a
fresher feed (trends/hot_fresh.py, every night since 2026-12-13); fit the centroids on the history and pass the
fresh posts through assign().
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HOT_VERSION = "hot-v1"
MODEL_FILE = "hot_model.npz"   # written next to hot.json: the topic centroids and each topic's usual weekly heat
DISCUSSION_PLATFORMS = ("hn", "hf_article")
DEFAULTS = {
    "enabled": True,
    "top_n": 30,                       # topics in hot.json (the list beside the trend cards shows all of them)
    "min_items": 3,                    # counted posts (notable HN stories + HF articles) a topic needs in the window
    "window_days": 7,
    "n_topics": 300,                   # k-means clusters (capped at docs / min_docs_per_topic)
    "min_docs_per_topic": 20,
    "hf_weight": 2.0,
    "max_per_author_day_topic": 2,     # burst limit, hf/community only (0 = off)
    "stories_per_topic": 2,            # HN stories stored per topic (the list shows two lines per topic)
    "reading_days": 60,
    "reading_min_similarity": 0.7,
    "reading_per_topic": 2,
    "baseline_weeks": 8,               # `vs_usual` = heat / the topic's mean weekly heat over these weeks
    "random_state": 42,
}
# words that say nothing about a topic in an HN / blog title
STOPWORDS = {"hn", "show", "ask", "tell", "launch", "new", "using", "use", "ai", "pdf", "video", "vs", "based",
             "introducing", "just", "like", "built", "build", "make", "does", "don", "way", "open", "source"}
NEEDED = ["post_id", "platform", "community", "created_at", "title", "score", "points_pct", "sample_weight",
          "author_hash", "url"]


def settings(cfg: dict | None) -> dict:
    return {**DEFAULTS, **(cfg or {})}


def normalize(emb: np.ndarray) -> np.ndarray:
    emb = np.asarray(emb, dtype=np.float32)
    return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)


def fit_topics(emb: np.ndarray, n_topics: int, random_state: int = 42) -> np.ndarray:
    """Cluster centres (unit length) of the discussion posts. `emb` must be normalize()d."""
    from sklearn.cluster import MiniBatchKMeans

    km = MiniBatchKMeans(n_clusters=n_topics, random_state=random_state, batch_size=4096, n_init=3).fit(emb)
    return normalize(km.cluster_centers_)


def assign(emb: np.ndarray, centroids: np.ndarray, chunk: int = 20_000) -> np.ndarray:
    """Topic of each post = the nearest centroid by cosine (both sides unit length)."""
    out = np.empty(len(emb), dtype=np.int32)
    for s in range(0, len(emb), chunk):
        out[s:s + chunk] = np.argmax(emb[s:s + chunk] @ centroids.T, axis=1)
    return out


def topic_labels(titles: pd.Series, topic: np.ndarray, n_topics: int, n_terms: int = 3) -> dict[int, str]:
    """Top c-TF-IDF terms of each topic's titles, e.g. "coding agents / agentic coding / coding"."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | STOPWORDS), ngram_range=(1, 2),
                         min_df=2 if len(titles) < 2000 else 3, max_features=40_000,
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\.\-]+\b")
    try:
        x = cv.fit_transform(titles.fillna("").str.lower())
    except ValueError:  # no term left (tiny or empty input)
        return {t: f"topic {t}" for t in range(n_topics)}
    terms = np.array(cv.get_feature_names_out())
    counts = np.zeros((n_topics, x.shape[1]), dtype=np.float32)
    for t in range(n_topics):
        rows = np.flatnonzero(topic == t)
        if len(rows):
            counts[t] = np.asarray(x[rows].sum(axis=0)).ravel()
    tf = counts / np.clip(counts.sum(axis=1, keepdims=True), 1, None)
    idf = np.log(1 + counts.sum(axis=1).mean() / np.clip(counts.sum(axis=0), 1, None))
    score = tf * idf
    return {t: " / ".join(terms[np.argsort(-score[t])[:n_terms]][score[t][np.argsort(-score[t])[:n_terms]] > 0])
            or f"topic {t}" for t in range(n_topics)}


def item_heat(docs: pd.DataFrame, topic: np.ndarray, c: dict) -> pd.DataFrame:
    """docs + topic, src ("hn" | "hf"), counted (does the post count towards heat) and h (its contribution)."""
    d = docs.reset_index(drop=True).copy()
    d["topic"] = topic
    d["created_at"] = pd.to_datetime(d["created_at"], utc=True)
    d["day"] = d["created_at"].dt.normalize()
    d["src"] = np.where(d["platform"] == "hn", "hn", "hf")
    is_hn = d["src"] == "hn"
    notable = is_hn & (pd.to_numeric(d["sample_weight"], errors="coerce").fillna(1.0) == 1.0)
    hf_pct = d.loc[~is_hn, "score"].rank(pct=True) if (~is_hn).any() else pd.Series(dtype=float)
    limited = d[(d["community"] == "hf/community") & d["author_hash"].notna()].sort_values("score", ascending=False)
    cap = int(c["max_per_author_day_topic"])
    over = (limited.index[limited.groupby(["author_hash", "day", "topic"]).cumcount() >= cap]
            if cap > 0 and len(limited) else pd.Index([]))
    d["counted"] = np.where(is_hn, notable, ~d.index.isin(over))
    d["h"] = 0.0
    d.loc[notable, "h"] = pd.to_numeric(d.loc[notable, "points_pct"], errors="coerce").fillna(0.5)
    hf_counted = ~is_hn & d["counted"]
    d.loc[hf_counted, "h"] = float(c["hf_weight"]) * hf_pct.reindex(d.index[hf_counted]).fillna(0.0)
    return d


def weekly_heat(d: pd.DataFrame, end: pd.Timestamp, window_days: int) -> pd.Series:
    w = d[(d["day"] > end - pd.Timedelta(days=window_days)) & (d["day"] <= end)]
    return w.groupby("topic")["h"].sum()


def _card(r) -> dict:
    return {"post_id": r.post_id, "platform": r.platform, "community": r.community, "title": str(r.title or "")[:200],
            "url": r.url, "score": int(r.score or 0), "created_at": r.created_at.isoformat()}


def build_hot(docs: pd.DataFrame, emb: np.ndarray, asof: pd.Timestamp, cfg: dict | None = None,
              centroids: np.ndarray | None = None, usual: np.ndarray | None = None,
              model: dict | None = None) -> dict:
    """hot.json payload. `docs` = the discussion posts (columns NEEDED), `emb` = their embeddings, row-aligned.
    `centroids` (unit length) skips the clustering, to score fresh posts against topics fitted earlier; `usual`
    (one value per topic) is then each topic's usual weekly heat, which a week of fresh posts cannot tell.
    `model` (a dict) receives what such a later run needs: {"centroids", "usual"} of this run."""
    c = settings(cfg)
    asof = pd.Timestamp(asof)
    asof = (asof.tz_localize("UTC") if asof.tzinfo is None else asof.tz_convert("UTC")).normalize()
    base = {"version": HOT_VERSION, "asof": str(asof.date()), "window_days": int(c["window_days"]),
            "params": {k: c[k] for k in ("n_topics", "min_items", "hf_weight", "max_per_author_day_topic",
                                         "reading_min_similarity", "reading_days")}}
    if centroids is None and len(docs) < 2 * int(c["min_docs_per_topic"]):
        return {**base, "topics": [], "note": f"only {len(docs)} discussion posts: not enough for a hot list"}
    if not len(docs):
        return {**base, "topics": [], "note": "no discussion posts in the feed"}
    e = normalize(emb)
    if centroids is None:
        k = int(max(2, min(int(c["n_topics"]), len(docs) // int(c["min_docs_per_topic"]))))
        centroids = fit_topics(e, k, int(c["random_state"]))
    k = len(centroids)
    topic = assign(e, centroids)
    labels = topic_labels(docs["title"].reset_index(drop=True), topic, k)
    d = item_heat(docs[NEEDED], topic, c)
    wd = int(c["window_days"])
    heat = weekly_heat(d, asof, wd)
    if usual is not None:
        usual = pd.Series(np.asarray(usual, dtype=float), index=range(k))
    else:
        past = [weekly_heat(d, asof - pd.Timedelta(days=wd * i), wd) for i in range(1, int(c["baseline_weeks"]) + 1)]
        usual = (pd.concat(past, axis=1).reindex(range(k)).fillna(0).mean(axis=1) if past
                 else pd.Series(0.0, index=range(k)))
    if model is not None:
        model.update(centroids=np.asarray(centroids, dtype=np.float32), usual=usual.to_numpy(dtype=np.float32))
    win = d[(d["day"] > asof - pd.Timedelta(days=wd)) & (d["day"] <= asof)]
    hf_rows = np.flatnonzero((d["src"] == "hf").to_numpy())
    recent_hf = hf_rows[((d["day"].iloc[hf_rows] > asof - pd.Timedelta(days=int(c["reading_days"])))
                         & (d["day"].iloc[hf_rows] <= asof)).to_numpy()]
    n_items = win[win["counted"]].groupby("topic").size()
    listed = heat[(heat > 0) & (n_items.reindex(heat.index).fillna(0) >= int(c["min_items"]))]
    topics = []
    for t in listed.sort_values(ascending=False).head(int(c["top_n"])).index:
        w = win[(win["topic"] == t) & win["counted"]]
        hn, hf = w[w["src"] == "hn"], w[w["src"] == "hf"]
        shown = set(hf["post_id"])
        reading = []
        if len(recent_hf):
            sim = e[recent_hf] @ centroids[t]
            for j in np.argsort(-sim):
                r = d.iloc[recent_hf[j]]
                if sim[j] < float(c["reading_min_similarity"]) or len(reading) >= int(c["reading_per_topic"]):
                    break
                if r.post_id not in shown:
                    reading.append({**_card(r), "similarity": round(float(sim[j]), 3)})
        topics.append({
            "hot_topic_id": int(t), "label": labels[t], "heat": round(float(heat[t]), 2),
            "hn_heat": round(float(hn["h"].sum()), 2), "hf_heat": round(float(hf["h"].sum()), 2),
            "hn_stories": int(len(hn)), "hf_articles": int(len(hf)),
            "authors": int(w["author_hash"].nunique()),
            # > 1 = hotter than this topic usually is (mean weekly heat of the weeks before); None = no history
            "vs_usual": round(float(heat[t] / usual[t]), 2) if usual[t] > 0 else None,
            "stories": [_card(r) for r in hn.nlargest(int(c["stories_per_topic"]), "score").itertuples()],
            "articles": [_card(r) for r in hf.nlargest(2, "score").itertuples()],
            "further_reading": reading,
        })
    return {**base, "n_topics": int(k), "topics": topics,
            "counts": {"docs": int(len(d)), "hn_in_window": int((win["src"] == "hn").sum()),
                       "hn_notable_in_window": int(((win["src"] == "hn") & win["counted"]).sum()),
                       "hf_in_window": int((win["src"] == "hf").sum()),
                       "hf_not_counted_burst_limit": int(((win["src"] == "hf") & ~win["counted"]).sum())}}


def write_hot_file(out_dir: Path, posts: pd.DataFrame, doc_post_ids: np.ndarray, embeddings_path: Path,
                   asof: pd.Timestamp, cfg: dict | None, log) -> dict | None:
    """Build hot.json for the trends snapshot from the warehouse. Returns the payload, or None when disabled or the
    topic model's embeddings are missing (embeddings.npy rows = doc_topics.parquet rows)."""
    c = settings(cfg)
    if not c["enabled"]:
        return None
    if not embeddings_path.exists():
        log.warning("no %s -> no hot list", embeddings_path.name)
        return None
    emb = np.load(embeddings_path, mmap_mode="r")
    if emb.shape[0] != len(doc_post_ids):
        log.warning("embeddings.npy has %d rows but doc_topics has %d -> no hot list", emb.shape[0], len(doc_post_ids))
        return None
    row = pd.Series(np.arange(len(doc_post_ids)), index=doc_post_ids)
    docs = posts[posts["platform"].isin(DISCUSSION_PLATFORMS) & posts["post_id"].isin(row.index)]
    docs = docs.drop_duplicates("post_id").reset_index(drop=True)
    for col in NEEDED:
        if col not in docs:
            docs[col] = None
    model: dict = {}
    payload = build_hot(docs, np.asarray(emb[row.loc[docs["post_id"]].to_numpy()]), asof, c, model=model)
    (out_dir / "hot.json").write_text(json.dumps(payload, indent=2))
    if model:  # the topics of this list, for the nightly fresh list (trends/hot_fresh.py): centroids + usual heat
        np.savez_compressed(out_dir / MODEL_FILE, centroids=model["centroids"], usual=model["usual"])
    log.info("hot.json: %d hot topics of %s (as of %s; %s)", len(payload["topics"]), payload.get("n_topics"),
             payload["asof"], payload.get("counts") or payload.get("note"))
    return payload
