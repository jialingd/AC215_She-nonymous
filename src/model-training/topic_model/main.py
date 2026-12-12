"""Topic-model container (baseline model): warehouse posts -> semantic topics.

Pipeline (BERTopic): sentence embeddings (fastembed all-MiniLM-L6-v2) -> UMAP (5-d)
-> HDBSCAN clusters -> c-TF-IDF keywords per topic. A KMeans variant is the simpler
baseline. With TOPIC_EXPERIMENTS=1 a small grid is run and every variant is logged to
data/experiments/topic_model.jsonl; the variant selected in configs/pipeline.yaml is
written as this stage's output.

Input : data/warehouse/posts.parquet (all accumulated posts), snapshot id from processed/LATEST
Output: data/topics/<snapshot_id>/
          doc_topics.parquet   post_id, topic_id, topic_prob
          topics.json          id, label, keywords, size, representative post ids
          embeddings.npy       (row order = doc_topics.parquet) reused by trends/rag
          manifest.json        params, metrics, model version, data lineage
"""

from __future__ import annotations

import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from rp_common import remote
from rp_common import (
    DATA_ROOT,
    Manifest,
    get_logger,
    load_config,
    resolve_snapshot,
    set_latest,
    stage_dir,
    write_manifest,
)
from rp_common.embeddings import Embedder
from rp_common.tracking import Tracker

log = get_logger("topic_model")
# Bumped by hand when the topic-model logic changes; written into manifest.json params so every topics/<sid>
# snapshot records which code produced it (v0.3 = the "fast" model: embed_max_chars, fit_sample, embedding cache).
MODEL_VERSION = "topics-baseline-v0.3"
EMBED_CHUNK = 5000         # log progress every this many posts
EMBED_CHECKPOINT = 50000   # save (and push) the embedding cache every this many new posts


# --------------------------------------------------------------------------- embedding cache
def _save_cache(path: Path, rel: str, ids: list[str], vecs: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    # float16 halves the cache size (bucket transfer); vectors are cast back to float32 when read.
    # Write to a temp file and rename, so an interrupted run never leaves a half-written cache.
    np.savez(tmp, ids=np.asarray(ids), vecs=vecs.astype(np.float16))
    tmp.replace(path)
    remote.push(rel)


def embed_cached(embedder: Embedder, post_ids: list[str], texts: list[str], max_chars: int) -> np.ndarray:
    """Embeddings of every post, in post order. fastembed vectors are cached by post_id in
    data/cache/embeddings/<model>_c<max_chars>.npz (and the bucket), so a run only embeds posts it has not
    seen before (a nightly run: a few hundred). Progress is logged, and the cache is checkpointed during a
    long first run so an interrupted run does not start from zero."""
    def run(txts, on_checkpoint=None):
        out, n, t0 = [], len(txts), time.time()
        for i in range(0, n, EMBED_CHUNK):
            out.append(np.asarray(embedder.embed(txts[i:i + EMBED_CHUNK]), dtype=np.float32))
            done = min(i + EMBED_CHUNK, n)
            rate = done / max(time.time() - t0, 1e-9)
            log.info("embedding %d/%d (%.0f docs/s, ~%.0f min left)", done, n, rate, (n - done) / rate / 60)
            if on_checkpoint and done % EMBED_CHECKPOINT == 0 and done < n:
                on_checkpoint(done, np.vstack(out))
        return np.vstack(out) if out else None

    if embedder.backend != "fastembed":  # tfidf is refit on the corpus every run: nothing to cache
        return run(texts)
    # The cache file name contains the model name and embed_max_chars: changing either one in configs/pipeline.yaml
    # starts a new cache instead of mixing vectors of different models / text lengths.
    key = re.sub(r"[^A-Za-z0-9]+", "-", embedder.name).strip("-") + f"_c{max_chars or 'all'}"
    rel = f"cache/embeddings/{key}.npz"
    path = DATA_ROOT / rel
    remote.pull(rel)
    old_ids, old_vecs = [], None
    if path.exists():
        z = np.load(path, allow_pickle=False)
        old_ids, old_vecs = z["ids"].tolist(), z["vecs"]
    index = {pid: i for i, pid in enumerate(old_ids)}
    pos = np.array([index.get(pid, -1) for pid in post_ids])
    missing = np.flatnonzero(pos < 0)
    log.info("embedding cache %s: %d of %d posts cached, %d to embed", rel, len(post_ids) - len(missing),
             len(post_ids), len(missing))

    # EMBED_CHECKPOINT is a multiple of EMBED_CHUNK, so run() calls this every 50k newly embedded posts.
    def checkpoint(done: int, new: np.ndarray) -> None:
        ids = old_ids + [post_ids[i] for i in missing[:done]]
        _save_cache(path, rel, ids, new if old_vecs is None else np.vstack([old_vecs, new.astype(np.float16)]))
        log.info("embedding cache checkpoint: %d posts", len(ids))

    new = run([texts[i] for i in missing], checkpoint) if len(missing) else None
    dim = old_vecs.shape[1] if old_vecs is not None else new.shape[1]
    emb = np.empty((len(post_ids), dim), dtype=np.float32)
    hit = pos >= 0
    if hit.any():
        emb[hit] = old_vecs[pos[hit]].astype(np.float32)
    if new is not None:
        emb[missing] = new
        ids = old_ids + [post_ids[i] for i in missing]
        _save_cache(path, rel, ids, new if old_vecs is None else np.vstack([old_vecs, new.astype(np.float16)]))
    return emb


URL_RE = re.compile(r"(?:https?://|www\.)\S+")


def strip_urls(text: str) -> str:
    """The text without links (keyword counting only; a post that is nothing but a link becomes "")."""
    return URL_RE.sub(" ", text or "").strip()


def build_topic_model(clustering: str, cfg: dict, n_docs: int):
    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

    stop = sorted(ENGLISH_STOP_WORDS | set(cfg.get("extra_stopwords", [])))
    # NB: in BERTopic the vectorizer runs on one concatenated "document" per topic (c-TF-IDF),
    # so min_df/max_df count topics, not posts -> keep min_df=1 or topic-specific words vanish.
    vectorizer = CountVectorizer(stop_words=stop, ngram_range=(1, 2), min_df=1,
                                 token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9]+\b")
    if clustering == "bertopic":
        from hdbscan import HDBSCAN
        from umap import UMAP

        # Values from configs/pipeline.yaml -> topic_model: n_neighbors=15, n_components=5. min_dist=0 packs similar
        # posts tightly (better for clustering than for plotting); cosine suits sentence embeddings. n_neighbors is
        # capped for tiny inputs (unit tests).
        dim_model = UMAP(
            n_neighbors=min(cfg["umap_n_neighbors"], n_docs - 1),
            n_components=cfg["umap_n_components"],
            min_dist=0.0,
            metric="cosine",
            random_state=cfg["random_state"],
        )
        cluster_model = HDBSCAN(
            # min_topic_size=15 (config) = smallest cluster HDBSCAN keeps; prediction_data=True is required so that
            # transform() can assign posts that were not in the fit sample.
            min_cluster_size=cfg["min_topic_size"], metric="euclidean",
            cluster_selection_method="eom", prediction_data=True,
        )
    elif clustering == "kmeans":
        from bertopic.dimensionality import BaseDimensionalityReduction
        from sklearn.cluster import KMeans

        dim_model = BaseDimensionalityReduction()  # cluster directly on embeddings
        cluster_model = KMeans(n_clusters=min(cfg["kmeans_k"], n_docs // 2), n_init=10,
                               random_state=cfg["random_state"])
    else:
        raise ValueError(clustering)
    return BERTopic(
        embedding_model=None,  # we pass precomputed embeddings
        umap_model=dim_model,
        hdbscan_model=cluster_model,
        vectorizer_model=vectorizer,
        ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
        top_n_words=cfg["top_n_words"],
        # no per-document probability matrix (slow with HDBSCAN on large data), so doc_topics has no topic_prob
        calculate_probabilities=False,
        verbose=False,
    )


def evaluate(topics: np.ndarray, embeddings: np.ndarray, keywords: dict[int, list[str]]) -> dict:
    from sklearn.metrics import silhouette_score

    mask = topics != -1
    m = {
        "n_topics": int(len(set(topics[mask]))),
        "outlier_fraction": round(float(1 - mask.mean()), 4),
    }
    if m["n_topics"] >= 2 and mask.sum() > m["n_topics"]:
        # silhouette is O(n^2): computed on a fixed-seed sample of at most 5,000 non-outlier posts
        m["silhouette_cosine"] = round(float(silhouette_score(embeddings[mask], topics[mask], metric="cosine",
                                                          sample_size=min(5000, int(mask.sum())), random_state=42)), 4)
    words = [w for k, ws in keywords.items() if k != -1 for w in ws[:10]]
    m["topic_diversity"] = round(len(set(words)) / max(len(words), 1), 4)  # 1.0 = no repeated keywords
    return m


def fit_pool(n: int, k: int, eligible: np.ndarray | None) -> np.ndarray | None:
    """Post indices to draw the fit sample from, or None = fit on every post (fit_transform).

    k = fit_sample (0 = no limit). `eligible` (bool per post) leaves posts out of the FIT only; every post still
    gets a topic with transform()."""
    pool = np.arange(n) if eligible is None else np.flatnonzero(eligible)
    if len(pool) == n and not 0 < k < n:
        return None
    return pool


def fit_variant(name: str, clustering: str, cfg: dict, docs: list[str], emb: np.ndarray,
                eligible: np.ndarray | None = None):
    t0 = time.time()
    n, k = len(docs), int(cfg.get("fit_sample") or 0)
    pool = fit_pool(n, k, eligible)
    sampled = pool is not None
    if sampled:
        k = min(k, len(pool)) if k else len(pool)
    tm = build_topic_model(clustering, cfg, k if sampled else n)
    if sampled:
        # fit on a random sample of the eligible posts (fast, small memory), then assign EVERY post with the
        # fitted model
        # seeded with random_state (42) so the same warehouse gives the same sample and topics
        idx = np.sort(np.random.default_rng(cfg["random_state"]).choice(pool, k, replace=False))
        tm.fit([docs[i] for i in idx], embeddings=emb[idx])
        topics = np.asarray(tm.transform(docs, embeddings=emb)[0])
        log.info("variant %s: fitted on %d of %d eligible posts, assigned all %d with transform()", name, k,
                 len(pool), n)
    else:
        topics, _ = tm.fit_transform(docs, embeddings=emb)
        topics = np.asarray(topics)
    if clustering == "bertopic" and (topics == -1).any() and (topics != -1).any():
        if sampled:
            # nearest topic by embedding similarity (cheap on 200k+ posts); keywords stay those of the fit
            topics = np.asarray(tm.reduce_outliers(docs, topics.tolist(), strategy="embeddings",
                                                   embeddings=emb, threshold=0.1))
        else:
            # reassign HDBSCAN outliers to the nearest topic by c-TF-IDF similarity (keeps a few as -1)
            topics = np.asarray(tm.reduce_outliers(docs, topics.tolist(), strategy="c-tf-idf", threshold=0.1))
            tm.update_topics(docs, topics=topics.tolist(), vectorizer_model=tm.vectorizer_model)
    keywords = {
        int(t): [w for w, _ in (tm.get_topic(t) or [])]
        for t in sorted(set(topics.tolist()))
    }
    metrics = evaluate(topics, emb, keywords)
    metrics["fit_seconds"] = round(time.time() - t0, 2)
    log.info("variant %-28s %s", name, metrics)
    return tm, topics, keywords, metrics


def main() -> None:
    from rp_common.cli import apply_cli_args

    apply_cli_args()  # --snapshot-id <sid> (Vertex pipeline) = SNAPSHOT_ID=<sid> (docker compose)
    cfg = load_config()["topic_model"]
    remote.pull_latest("processed")
    snapshot_id = resolve_snapshot("processed")
    remote.pull(f"processed/{snapshot_id}/manifest.json", "warehouse/posts.parquet", "experiments/topic_model.jsonl")
    out_dir = stage_dir("topics", snapshot_id)
    # W&B (no-op without WANDB_API_KEY): params + one row per topic-model variant + the selected variant's metrics
    tracker = Tracker("topic_model", snapshot_id,
                      config={**cfg, "topic_experiments": os.environ.get("TOPIC_EXPERIMENTS") == "1"})
    variant_rows = []

    posts = pd.read_parquet(DATA_ROOT / "warehouse" / "posts.parquet")
    docs = posts["text"].tolist()
    log.info("snapshot_id=%s fitting on %d warehouse posts (%s .. %s)", snapshot_id, len(posts),
             posts["created_at"].min(), posts["created_at"].max())

    # embed the start of each post only (title + first sentences): arXiv abstracts are long and CPU time grows
    # with text length; the full text is still used for the c-TF-IDF keywords
    max_chars = int(cfg.get("embed_max_chars") or 0)
    emb_texts = [d[:max_chars] for d in docs] if max_chars else docs
    embedder = Embedder(cfg["embedding_backend"], cfg["embedding_model"]).fit(emb_texts)
    t0 = time.time()
    emb = embed_cached(embedder, posts["post_id"].tolist(), emb_texts, max_chars)
    # From here on `docs` only feeds the c-TF-IDF keywords: take the links out. BERTopic deletes punctuation before
    # counting words, so "https://www.theverge.com/ai/1013195/ai-agents-blocked-web" became the single word
    # "httpswwwthevergecomai1013195aiagentsblockedweb" and ended up in topic labels (9 topics on 2026-12-01).
    # The embeddings above are made from the unchanged text, so the embedding cache stays valid.
    docs = [strip_urls(d) for d in docs]
    log.info("embedded %d docs with %s (%s) dim=%d in %.1fs", len(docs), embedder.backend, embedder.name,
             emb.shape[1], time.time() - t0)

    # The variant configured in pipeline.yaml is the stage output; with TOPIC_EXPERIMENTS=1 the extra grid variants
    # are only logged to experiments/topic_model.jsonl ("selected": false) for comparison (docs/experiments.md).
    primary = f"{cfg['clustering']}_mts{cfg['min_topic_size']}"
    variants = {primary: (cfg["clustering"], cfg)}
    if os.environ.get("TOPIC_EXPERIMENTS") == "1":
        for mts in (5, 8, 15):
            variants.setdefault(f"bertopic_mts{mts}", ("bertopic", {**cfg, "min_topic_size": mts}))
        for k in (6, 8, 12):
            variants.setdefault(f"kmeans_k{k}", ("kmeans", {**cfg, "kmeans_k": k}))

    exp_dir = DATA_ROOT / "experiments"
    exp_dir.mkdir(parents=True, exist_ok=True)
    result = None
    eligible = None
    if cfg.get("fit_exclude_hf_papers", True):
        # a Hugging Face daily paper is an arXiv paper that is already in the warehouse: its near-copy would
        # weigh that paper twice in topic discovery. It still gets a topic via transform().
        eligible = ~((posts["platform"] == "hf") & (posts["kind"] == "paper")).to_numpy()
        log.info("topic fit leaves out %d Hugging Face paper rows (they are still assigned a topic)",
                 int((~eligible).sum()))
    for name, (clustering, vcfg) in variants.items():
        tm, topics, keywords, metrics = fit_variant(name, clustering, vcfg, docs, emb, eligible)
        with open(exp_dir / "topic_model.jsonl", "a") as f:
            f.write(json.dumps({
                "ts": datetime.now(timezone.utc).isoformat(),
                "snapshot_id": snapshot_id,
                "variant": name,
                "embedding": embedder.name,
                "n_docs": len(docs),
                "params": {k: vcfg[k] for k in ("clustering", "min_topic_size", "umap_n_neighbors",
                                                 "umap_n_components", "kmeans_k", "random_state")},
                "metrics": metrics,
                "selected": name == primary,
            }) + "\n")
        variant_rows.append({"variant": name, "clustering": clustering, "selected": name == primary, **metrics})
        if name == primary:
            result = (tm, topics, keywords, metrics)

    tracker.table("topic_variants", variant_rows)
    tm, topics, keywords, metrics = result
    # Note: the topic model is fitted on posts from ALL dates, so the trends backtest inherits look-ahead from the
    # topic definitions (listed as a known limit in docs/experiments.md).
    posts = posts.assign(topic_id=topics)
    doc_topics = posts[["post_id", "topic_id"]]
    doc_topics.to_parquet(out_dir / "doc_topics.parquet", index=False)
    np.save(out_dir / "embeddings.npy", emb)
    embedder.save(out_dir / "embedder.joblib")

    # representative posts = closest to topic centroid in embedding space
    topic_rows = []
    for t, kws in keywords.items():
        idx = np.where(topics == t)[0]
        centroid = emb[idx].mean(0)
        sims = emb[idx] @ centroid / (np.linalg.norm(emb[idx], axis=1) * np.linalg.norm(centroid) + 1e-9)
        reps = posts.iloc[idx[np.argsort(-sims)[:5]]]
        sub = posts.iloc[idx]
        topic_rows.append({
            "topic_id": t,
            "label": "outliers" if t == -1 else " / ".join(kws[:3]),
            "keywords": kws,
            "size": int(len(idx)),
            "platforms": sub["platform"].value_counts().to_dict(),
            "communities": sub["community"].value_counts().head(5).to_dict(),
            "arxiv_ids": pd.Series([a for lst in sub["arxiv_ids"] for a in lst]).value_counts().head(5).to_dict(),
            "representative_post_ids": reps["post_id"].tolist(),
        })
    (out_dir / "topics.json").write_text(json.dumps(topic_rows, indent=2))

    m = Manifest(snapshot_id=snapshot_id, stage="topics",
                 params={**cfg, "embedding_backend": embedder.backend, "model_version": MODEL_VERSION})
    m.add_parent("processed", snapshot_id)
    for fname, rows in (("doc_topics.parquet", len(doc_topics)), ("topics.json", len(topic_rows)),
                        ("embeddings.npy", len(emb))):
        m.add_file(out_dir / fname, rows=rows)
    m.metrics = {**metrics, "n_docs": len(docs), "embedding_dim": int(emb.shape[1])}
    write_manifest(m)
    # LATEST is moved only after the manifest is written, so downstream stages never see a half-finished snapshot
    set_latest("topics", snapshot_id)
    remote.push(f"topics/{snapshot_id}", "experiments/topic_model.jsonl", "topics/LATEST")
    tracker.summary({**{f"selected/{k}": v for k, v in metrics.items()}, "n_docs": len(docs)})
    tracker.finish()
    log.info("done. %d topics. top: %s", metrics["n_topics"],
             [r["label"] for r in sorted(topic_rows, key=lambda r: -r["size"]) if r["topic_id"] != -1][:8])


if __name__ == "__main__":
    main()
