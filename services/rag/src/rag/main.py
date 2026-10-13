"""RAG container: posts -> chunks -> embeddings -> ChromaDB, plus an end-to-end retrieval demo.

The LLM explanation layer (MS3+) will ask "why is topic X rising?" and ground its answer in
posts retrieved from this collection. For MS2 we build the index and prove retrieval works.

Input : data/warehouse/posts.parquet, data/topics/<snapshot_id>/doc_topics.parquet (topic metadata)
Output: ChromaDB collection (server at $CHROMA_HOST:$CHROMA_PORT, or embedded at data/chroma)
        data/rag/<snapshot_id>/chunks.parquet            chunk_id, post_id, text, metadata
        data/rag/<snapshot_id>/retrieval_examples.json   query -> top-k retrieved chunks
        data/rag/<snapshot_id>/embedder.joblib           (tfidf backend only)
        data/rag/<snapshot_id>/manifest.json
"""

from __future__ import annotations

import json
import os
import re
import time

import pandas as pd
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

log = get_logger("rag")


def chunk_text(text: str, chunk_words: int, overlap: int) -> list[str]:
    """Word-window chunking. Most posts fit in one chunk; long Reddit self-posts are split
    with overlap so a retrieved chunk keeps enough context."""
    words = text.split()
    if len(words) <= chunk_words:
        return [text]
    step = chunk_words - overlap
    return [" ".join(words[i:i + chunk_words]) for i in range(0, max(len(words) - overlap, 1), step)]


def make_chunks(posts: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for p in posts.itertuples(index=False):
        for i, c in enumerate(chunk_text(p.text, cfg["chunk_words"], cfg["chunk_overlap"])):
            rows.append({
                "chunk_id": f"{p.post_id}#{i}",
                "post_id": p.post_id,
                "chunk_index": i,
                "text": c,
                "platform": p.platform,
                "community": p.community,
                "created_at": p.created_at.isoformat(),
                "day": p.created_at.strftime("%Y-%m-%d"),
                "topic_id": int(p.topic_id),
                "score": int(p.score),
                "url": p.url or "",
            })
    return pd.DataFrame(rows)


def chroma_client():
    import chromadb

    host = os.environ.get("CHROMA_HOST")
    if host:
        port = int(os.environ.get("CHROMA_PORT", "8000"))
        for attempt in range(30):  # wait for the chroma container to come up
            try:
                c = chromadb.HttpClient(host=host, port=port)
                c.heartbeat()
                log.info("connected to ChromaDB server %s:%d", host, port)
                return c
            except Exception as e:  # noqa: BLE001
                log.info("waiting for ChromaDB (%s) ...", type(e).__name__)
                time.sleep(2)
        raise RuntimeError("ChromaDB server not reachable")
    path = DATA_ROOT / "chroma"
    log.info("using embedded ChromaDB at %s", path)
    return chromadb.PersistentClient(path=str(path))


def collection_name(base: str, embedder: Embedder) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", f"{base}__{embedder.backend}")[:60]


def main() -> None:
    cfg = load_config()["rag"]
    snapshot_id = resolve_snapshot("topics")
    out_dir = stage_dir("rag", snapshot_id)
    posts = pd.read_parquet(DATA_ROOT / "warehouse" / "posts.parquet")
    dt = pd.read_parquet(DATA_ROOT / "topics" / snapshot_id / "doc_topics.parquet")
    posts = posts.merge(dt, on="post_id", how="left").fillna({"topic_id": -1})

    chunks = make_chunks(posts, cfg)
    log.info("snapshot_id=%s chunked %d posts -> %d chunks (chunk_words=%d overlap=%d)", snapshot_id,
             len(posts), len(chunks), cfg["chunk_words"], cfg["chunk_overlap"])

    embedder = Embedder(cfg["embedding_backend"], cfg["embedding_model"]).fit(chunks["text"].tolist())
    t0 = time.time()
    vecs = embedder.embed(chunks["text"].tolist())
    log.info("embedded %d chunks with %s dim=%d in %.1fs", len(chunks), embedder.name, vecs.shape[1], time.time() - t0)
    embedder.save(out_dir / "embedder.joblib")

    client = chroma_client()
    name = collection_name(cfg["collection"], embedder)
    try:
        client.delete_collection(name)  # rebuild each run -> index always matches this snapshot
    except Exception:  # noqa: BLE001
        pass
    col = client.create_collection(
        name, embedding_function=None,
        metadata={"hnsw:space": "cosine", "snapshot_id": snapshot_id, "embedding": embedder.name},
    )
    meta_cols = ["post_id", "chunk_index", "platform", "community", "created_at", "day", "topic_id", "score", "url"]
    B = 500
    for i in range(0, len(chunks), B):
        part = chunks.iloc[i:i + B]
        col.add(ids=part["chunk_id"].tolist(), documents=part["text"].tolist(),
                embeddings=vecs[i:i + B].tolist(), metadatas=part[meta_cols].to_dict("records"))
    log.info("upserted %d chunks into collection %r (count=%d)", len(chunks), name, col.count())
    chunks.to_parquet(out_dir / "chunks.parquet", index=False)

    # ---- end-to-end retrieval demo: query -> embedding -> top-k chunks (+ metadata)
    examples = []
    for q in cfg["example_queries"]:
        qv = embedder.embed([q])[0].tolist()
        res = col.query(query_embeddings=[qv], n_results=cfg["top_k"],
                        include=["documents", "metadatas", "distances"])
        hits = [
            {"rank": i + 1, "similarity": round(1 - d, 4), "text": doc, **{k: md[k] for k in ("post_id", "platform", "community", "day", "topic_id", "url")}}
            for i, (doc, md, d) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))
        ]
        examples.append({"query": q, "top_k": cfg["top_k"], "collection": name, "results": hits})
        log.info("QUERY: %s", q)
        for h in hits:
            log.info("  %d. sim=%.3f [%s %s %s] %s", h["rank"], h["similarity"], h["platform"], h["community"],
                     h["day"], h["text"][:110].replace("\n", " "))
    (out_dir / "retrieval_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False))

    m = Manifest(snapshot_id=snapshot_id, stage="rag",
                 params={**cfg, "embedding": embedder.name, "collection_name": name})
    m.add_parent("topics", snapshot_id)
    m.add_file(out_dir / "chunks.parquet", rows=len(chunks))
    m.add_file(out_dir / "retrieval_examples.json", rows=len(examples))
    m.metrics = {"n_posts": len(posts), "n_chunks": len(chunks), "collection_count": col.count(),
                 "embedding_dim": int(vecs.shape[1])}
    write_manifest(m)
    set_latest("rag", snapshot_id)
    log.info("done.")


if __name__ == "__main__":
    main()
