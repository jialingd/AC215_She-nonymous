"""RAG container: research-paper knowledge base -> chunks -> embeddings -> ChromaDB, plus a retrieval demo.

The knowledge base is NOT the daily social data. It is a corpus of papers that the explanation
layer cites when it says *why* a topic is rising:

conference papers (NeurIPS / ICML / ICLR) uploaded by the team as files into data/kb/raw/
(jsonl / json / csv / parquet, one paper per row, format below). Only the venues listed in
rag.venues are indexed; the arXiv papers collected by the pipeline are NOT part of the knowledge
base (they are a trend signal only), so the index does not change with the nightly runs.

This folder holds only the processing code. The paper files are a static corpus that the team imports manually (no crawler) and
commits to git in data/kb/raw/.

Paper record (column names; aliases in brackets are accepted):
    paper_id  [id]                 unique id, e.g. "neurips2024-1234" or an arXiv id
    title                          required
    abstract  [summary, text]      required (rows without title+abstract are dropped)
    authors                        list or "A; B; C" string (optional)
    venue     [conference, source] "NeurIPS" | "ICML" | "ICLR" | "arXiv" | ...
    year                           int (optional if published is given)
    published [date, created_at]   ISO date (optional)
    url       [link, pdf_url]      optional

Input : data/kb/raw/*
Encoder: rag.embedding_model in configs/pipeline.yaml. Since MS5 the fine-tuned MiniLM (embedding-tuner, ONNX
export models/embedding/<sid>/onnx, pulled from the bucket); the collection is named after the model version
(collection_name) and the manifest records model + sha256, from which the api builds its query encoder.

Output: ChromaDB collection (server at $CHROMA_HOST:$CHROMA_PORT, or embedded at data/chroma)
        data/rag/<snapshot_id>/papers.parquet            normalized knowledge base (one row per paper)
        data/rag/<snapshot_id>/chunks.parquet            chunk_id, paper_id, text, metadata
        data/rag/<snapshot_id>/retrieval_examples.json   query -> top-k retrieved chunks
        data/rag/<snapshot_id>/embedder.joblib           (tfidf backend only)
        data/rag/<snapshot_id>/manifest.json             params, KB file hashes, fingerprint
        data/rag/<snapshot_id>/chroma/                   file-based copy of the collection (api on Cloud Run)
If the knowledge base and settings are unchanged since the last run (same fingerprint), the
existing collection is reused instead of re-embedding everything.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import time
from pathlib import Path

import pandas as pd
from rp_common import remote
from rp_common import (
    DATA_ROOT,
    Manifest,
    file_sha256,
    get_logger,
    load_config,
    new_snapshot_id,
    set_latest,
    stage_dir,
    write_manifest,
)
from rp_common.embeddings import Embedder

log = get_logger("rag")

KB_EXTENSIONS = (".jsonl", ".json", ".csv", ".parquet")
ALIASES = {
    "paper_id": ["paper_id", "id", "arxiv_id", "openreview_id"],
    "title": ["title"],
    "abstract": ["abstract", "summary", "text"],
    "authors": ["authors", "author"],
    "venue": ["venue", "conference", "source"],
    "year": ["year"],
    "published": ["published", "date", "created_at", "publication_date"],
    "url": ["url", "link", "pdf_url", "abs_url"],
}
CONFERENCES = {"neurips": "NeurIPS", "nips": "NeurIPS", "icml": "ICML", "iclr": "ICLR"}
META_COLS = ["post_id", "chunk_index", "title", "platform", "community", "venue", "year", "day",
             "topic_id", "score", "url"]


# --------------------------------------------------------------------------- chunking
def chunk_text(text: str, chunk_words: int, overlap: int) -> list[str]:
    """Word-window chunking. Most abstracts fit in one chunk; longer texts are split
    with overlap so a retrieved chunk keeps enough context."""
    words = text.split()
    if len(words) <= chunk_words:
        return [text]
    # chunk_words=200, chunk_overlap=40 (configs/pipeline.yaml -> rag): an abstract (~150-250 words) is usually one
    # chunk; longer texts advance by 160 words, and the 40 shared words keep context across a chunk boundary.
    step = chunk_words - overlap
    return [" ".join(words[i:i + chunk_words]) for i in range(0, max(len(words) - overlap, 1), step)]


# --------------------------------------------------------------------------- knowledge base
def _read_any(path: Path) -> pd.DataFrame:
    if path.suffix == ".jsonl":
        return pd.read_json(path, lines=True, dtype=False)
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        return pd.DataFrame(data["papers"] if isinstance(data, dict) and "papers" in data else data)
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype=str, keep_default_na=False)
    return pd.read_parquet(path)


def _pick(df: pd.DataFrame, field: str) -> pd.Series:
    for c in ALIASES[field]:
        if c in df.columns:
            return df[c]
    return pd.Series([None] * len(df), index=df.index, dtype=object)


def _authors(v) -> list[str]:
    if isinstance(v, (list, tuple)):
        return [str(a) for a in v]
    if hasattr(v, "tolist"):  # numpy array from parquet
        return [str(a) for a in v.tolist()]
    if isinstance(v, str) and v.strip():
        return [a.strip() for a in re.split(r";|\band\b|,(?=\s*[A-Z])", v) if a.strip()]
    return []


def _venue(v, fallback: str) -> str:
    s = str(v or "").strip()
    if not s or s.lower() in {"nan", "none"}:
        s = fallback
    return CONFERENCES.get(s.lower(), s)


def normalize_papers(df: pd.DataFrame, default_venue: str) -> pd.DataFrame:
    """Map any supported column layout onto the paper schema and drop unusable rows."""
    out = pd.DataFrame({
        "paper_id": _pick(df, "paper_id").astype(str),
        "title": _pick(df, "title").fillna("").astype(str).str.strip(),
        "abstract": _pick(df, "abstract").fillna("").astype(str).str.strip(),
        "authors": _pick(df, "authors").map(_authors),
        "venue": _pick(df, "venue").map(lambda v: _venue(v, default_venue)),
        "year": pd.to_numeric(_pick(df, "year"), errors="coerce"),
        "published": pd.to_datetime(_pick(df, "published"), utc=True, errors="coerce"),
        "url": _pick(df, "url").fillna("").astype(str),
    })
    out["year"] = out["year"].fillna(out["published"].dt.year).astype("Int64")
    missing_id = out["paper_id"].isin(["", "None", "nan"])
    out.loc[missing_id, "paper_id"] = [
        # id from the title hash: stable across runs, so chunk ids (and the fingerprint) do not change
        "kb-" + hashlib.sha1(t.lower().encode()).hexdigest()[:12] for t in out.loc[missing_id, "title"]
    ]
    out = out[(out["title"].str.len() > 0) & (out["abstract"].str.len() >= 40)]
    out["source"] = out["venue"].map(lambda v: "arxiv" if v.lower() == "arxiv" else "conference")
    return out.reset_index(drop=True)


def kb_files(kb_dir: Path) -> list[Path]:
    if not kb_dir.exists():
        return []
    return sorted(p for p in kb_dir.rglob("*") if p.is_file() and p.suffix in KB_EXTENSIONS)


def load_kb_files(files: list[Path]) -> pd.DataFrame:
    """Read every KB file. The venue defaults to the file or folder name (e.g. iclr_2025.csv -> ICLR)."""
    frames = []
    for f in files:
        hint = next((CONFERENCES[k] for k in CONFERENCES if k in f.as_posix().lower()),
                    "arXiv" if "arxiv" in f.as_posix().lower() else "unknown")
        df = normalize_papers(_read_any(f), hint)
        log.info("KB file %s: %d papers", f.name, len(df))
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else normalize_papers(pd.DataFrame(), "unknown")


def keep_venues(papers: pd.DataFrame, venues: list[str]) -> pd.DataFrame:
    """Keep only papers from the configured venues (case-insensitive, e.g. NeurIPS / ICML / ICLR)."""
    allowed = {CONFERENCES.get(v.lower(), v).lower() for v in venues}
    keep = papers["venue"].str.lower().isin(allowed)
    if (~keep).any():
        log.info("skipped %d papers from other venues: %s", int((~keep).sum()),
                 papers.loc[~keep, "venue"].value_counts().head(10).to_dict())
    return papers[keep].reset_index(drop=True)


def dedup_papers(papers: pd.DataFrame) -> pd.DataFrame:
    """One row per paper. If the same title appears as an arXiv preprint and a conference paper,
    keep the conference version."""
    papers = papers.assign(_t=papers["title"].str.lower().str.replace(r"\W+", " ", regex=True).str.strip(),
                           _rank=(papers["source"] == "arxiv").astype(int))
    papers = papers.sort_values(["_rank"]).drop_duplicates("paper_id").drop_duplicates("_t")
    return papers.drop(columns=["_t", "_rank"]).sort_values(["year", "paper_id"], na_position="first").reset_index(drop=True)


def make_chunks(papers: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    rows = []
    for p in papers.itertuples(index=False):
        day = (p.published.date().isoformat() if pd.notna(p.published)
               else (f"{int(p.year)}-01-01" if pd.notna(p.year) else ""))
        year = int(p.year) if pd.notna(p.year) else 0
        # the title is embedded together with the abstract: it is the densest summary of the paper
        text = f"{p.title}. {p.abstract}"
        for i, c in enumerate(chunk_text(text, cfg["chunk_words"], cfg["chunk_overlap"])):
            rows.append({
                "chunk_id": f"{p.paper_id}#{i}",
                "post_id": p.paper_id,          # kept as post_id so api/frontend render it like a post
                "chunk_index": i,
                "text": c,
                "title": p.title,
                "platform": p.source,           # "conference" | "arxiv"
                "community": f"{p.venue} {year}" if year else p.venue,
                "venue": p.venue,
                "year": year,
                "day": day,
                "topic_id": -1,                 # papers are not assigned to social-data topics
                "score": 0,
                "url": p.url or "",
            })
    return pd.DataFrame(rows, columns=["chunk_id", "text", *META_COLS])


# Bump when chunking / normalisation / metadata code changes in a way that should rebuild the index. Part of the
# fingerprint below, so a code change invalidates the "reuse the existing collection" shortcut (MS2 review finding:
# the fingerprint ignored code changes). v1 = MS2 index; v2 = MS3 (embedded export added, chunk code unchanged).
RAG_CODE_VERSION = "rag-v2"


def fingerprint(files: list[Path], cfg: dict, embedding: str) -> str:
    h = hashlib.sha256()
    for f in files:
        h.update(f"{f.name}:{file_sha256(f)}\n".encode())
    # Fingerprint = KB file names + contents + chunking / collection / venue settings + embedding model. Equal to
    # the previous run's kb_fingerprint -> the existing Chroma collection is reused instead of re-embedding.
    # RAG_CODE_VERSION stands in for the chunking code: bump it when that code changes.
    h.update(json.dumps({k: cfg.get(k) for k in ("chunk_words", "chunk_overlap", "collection", "venues")},
                        sort_keys=True).encode())
    h.update(embedding.encode())
    h.update(RAG_CODE_VERSION.encode())  # code changes rebuild the index too (see RAG_CODE_VERSION)
    return h.hexdigest()[:16]


# --------------------------------------------------------------------------- vector DB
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


def embedding_model(cfg: dict) -> str:
    """The encoder to index with: rag.embedding_model, unless RAG_EMBEDDING_MODEL overrides it (`just demo` keeps the
    base MiniLM: the fine-tuned export lives in the team bucket, which the demo cannot read). The collection name and
    the manifest record the model actually used, and the api embeds queries with that one."""
    return os.environ.get("RAG_EMBEDDING_MODEL", "").strip() or cfg["embedding_model"]


def collection_name(base: str, embedder: Embedder) -> str:
    """The embedding model is part of the name, so vectors of different models never end up in one collection,
    and an index is never queried with another encoder (the api opens the collection by the name in the manifest
    and embeds the query with the model the manifest names). Base model: researchpulse_papers_sentence-
    transformers_all-MiniLM-L6-v2 (unchanged since MS2); fine-tuned export models/embedding/<sid>/onnx (MS5):
    researchpulse_papers_ft-<sid>, i.e. the model version (the tuning snapshot id) is in the name."""
    return re.sub(r"[^a-zA-Z0-9_-]", "_", f"{base}_{embedder.tag}")[:60]


EMBEDDED_DIR = "chroma"  # rag/<sid>/chroma/: file-based copy of the collection for readers without a Chroma server


def export_embedded(col, path: Path, name: str, batch: int = 2000) -> int:
    """Copy a collection into an embedded (file-based) Chroma at `path` and return its count.

    The pipeline writes to the Chroma *server* of docker-compose, which Cloud Run cannot reach. The api there
    instead pulls rag/<sid>/chroma/ from the bucket and opens it with chromadb.PersistentClient (same chromadb
    version in both lock files). Reads back through col.get() so it also works when the collection was reused
    from a previous run (no vectors in memory then). Same name + cosine space, so the api's query code is unchanged.
    """
    import chromadb

    # Replace through the client, not by deleting the folder: chromadb keeps one client per path in a process,
    # and a wiped folder under a live client raises "already exists" on the next create.
    # PersistentClient = embedded Chroma: everything lives in files under `path` (SQLite + HNSW index), no server.
    # This is what the api on Cloud Run opens after pulling the folder from the bucket.
    client = chromadb.PersistentClient(path=str(path))
    try:
        client.delete_collection(name)
    except Exception:  # noqa: BLE001 - nothing to replace
        pass
    # embedding_function=None: we pass the vectors ourselves (same as the server collection), and hnsw:space=cosine
    # so distances mean the same thing as in the server; the api turns them into similarity = 1 - distance.
    dst = client.create_collection(name, embedding_function=None, metadata={"hnsw:space": "cosine"})
    n = col.count()
    # Copy in pages: col.get() with limit/offset returns `batch` rows at a time, so ~41k chunks never sit in
    # memory twice (source + copy). Every page is added to the destination before the next one is fetched.
    for offset in range(0, n, batch):
        r = col.get(include=["embeddings", "documents", "metadatas"], limit=batch, offset=offset)
        if not r["ids"]:  # defensive: the server collection shrank while we were copying
            break
        # embeddings come back as numpy arrays; chromadb's add() wants plain lists of floats
        dst.add(ids=r["ids"], embeddings=[list(map(float, e)) for e in r["embeddings"]],
                documents=r["documents"], metadatas=r["metadatas"])
    return dst.count()  # the caller logs this and writes it into the manifest (embedded_count)


def previous_run() -> dict | None:
    sid = remote.pull_latest("rag") if remote.enabled() else None
    p = DATA_ROOT / "rag" / "LATEST"
    if not p.exists():
        return None
    sid = sid or p.read_text().strip()
    remote.pull(f"rag/{sid}/manifest.json", f"rag/{sid}/embedder.joblib")
    m = DATA_ROOT / "rag" / sid / "manifest.json"
    return {"snapshot_id": sid, **json.loads(m.read_text())} if m.exists() else None


# --------------------------------------------------------------------------- main
def main() -> None:
    cfg = load_config()["rag"]
    snapshot_id = remote.pull_latest("processed") if remote.enabled() else None
    try:
        snapshot_id = snapshot_id or os.environ.get("SNAPSHOT_ID") or (DATA_ROOT / "processed" / "LATEST").read_text().strip()
    except FileNotFoundError:  # knowledge-base-only run, no pipeline data yet
        snapshot_id = new_snapshot_id()
    out_dir = stage_dir("rag", snapshot_id)
    # paper files: the bucket's copy of kb/raw/ plus the files committed to git (bind-mounted data/kb/raw/);
    # files that exist only locally are uploaded, so the bucket always holds the full knowledge base
    remote.pull(cfg["kb_dir"])
    remote.push(cfg["kb_dir"])

    files = kb_files(DATA_ROOT / cfg["kb_dir"])
    if not files:
        log.warning("no paper files in %s (see src/rag-indexer/README.md)", DATA_ROOT / cfg["kb_dir"])
    papers = load_kb_files(files)
    if cfg.get("venues"):
        papers = keep_venues(papers, cfg["venues"])
    papers = dedup_papers(papers)
    if papers.empty:
        # exit 0 so the api still starts; it answers "no papers in the knowledge base yet" until files are added
        log.warning("knowledge base is empty: add NeurIPS / ICML / ICLR paper files to data/kb/raw/ "
                    "-> no vector index built this run")
        m = Manifest(snapshot_id=snapshot_id, stage="rag", params={**cfg, "collection_name": None, "kb_files": []})
        m.metrics = {"papers": 0, "chunks": 0}
        write_manifest(m)
        set_latest("rag", snapshot_id)
        remote.push(f"rag/{snapshot_id}", "rag/LATEST")
        return
    log.info("snapshot_id=%s knowledge base: %d papers %s", snapshot_id, len(papers),
             papers.groupby("venue").size().to_dict())

    chunks = make_chunks(papers, cfg)
    embedder = Embedder(cfg["embedding_backend"], embedding_model(cfg))
    # fine-tuned model (models/embedding/<sid>/onnx): resolved (pulled from the bucket) before any work, and its
    # sha256 goes into the fingerprint and the manifest; the api refuses to query the index with other bytes
    model_sha = embedder.model_sha256()
    fp = fingerprint(files, cfg, embedder.name + (f"@{model_sha[:16]}" if model_sha else ""))
    client = chroma_client()
    name = collection_name(cfg["collection"], embedder)

    prev = previous_run()
    col, reused_from = None, None
    # Reuse only if the fingerprint matches AND the collection still holds exactly as many chunks (it may have
    # been wiped, e.g. a new Chroma volume). A rerun on the same snapshot id always rebuilds.
    if prev and prev.get("metrics", {}).get("kb_fingerprint") == fp and prev["snapshot_id"] != snapshot_id:
        try:
            col = client.get_collection(name)
            if col.count() == len(chunks):
                reused_from = prev["snapshot_id"]
                prev_dir = DATA_ROOT / "rag" / reused_from
                if (prev_dir / "embedder.joblib").exists():
                    shutil.copy(prev_dir / "embedder.joblib", out_dir / "embedder.joblib")
                embedder.load(out_dir / "embedder.joblib")
                log.info("knowledge base unchanged (fingerprint %s) -> reusing collection %r from %s",
                         fp, name, reused_from)
            else:
                col = None
        except Exception:  # noqa: BLE001 - collection missing -> rebuild
            col = None

    if col is None:
        log.info("chunked %d papers -> %d chunks (chunk_words=%d overlap=%d)", len(papers), len(chunks),
                 cfg["chunk_words"], cfg["chunk_overlap"])
        embedder.fit(chunks["text"].tolist())
        t0 = time.time()
        vecs = embedder.embed(chunks["text"].tolist())
        log.info("embedded %d chunks with %s dim=%d in %.1fs", len(chunks), embedder.name, vecs.shape[1],
                 time.time() - t0)
        embedder.save(out_dir / "embedder.joblib")
        try:
            client.delete_collection(name)
        except Exception:  # noqa: BLE001
            pass
        col = client.create_collection(
            # embedding_function=None: we pass our own vectors, so queries must be embedded with the same Embedder
            # (the api builds it from the same rag config). hnsw:space=cosine -> distance = 1 - cosine similarity.
            name, embedding_function=None,
            metadata={"hnsw:space": "cosine", "snapshot_id": snapshot_id, "embedding": embedder.name},
        )
        B = 500
        for i in range(0, len(chunks), B):
            part = chunks.iloc[i:i + B]
            col.add(ids=part["chunk_id"].tolist(), documents=part["text"].tolist(),
                    embeddings=vecs[i:i + B].tolist(), metadatas=part[META_COLS].to_dict("records"))
        log.info("added %d chunks to collection %r (count=%d)", len(chunks), name, col.count())

    papers.to_parquet(out_dir / "papers.parquet", index=False)
    chunks.to_parquet(out_dir / "chunks.parquet", index=False)

    # ---- end-to-end retrieval demo: query -> embedding -> top-k chunks (+ metadata)
    examples = []
    # Example: "What is known about diffusion models for text generation?" (config example_queries) is embedded
    # with MiniLM, Chroma returns the top_k=5 nearest chunks with venue / year / url metadata, and the hits are
    # saved in retrieval_examples.json (results of a real run: docs/rag.md).
    for q in cfg["example_queries"]:
        res = col.query(query_embeddings=[embedder.embed([q])[0].tolist()], n_results=cfg["top_k"])
        hits = [
            {"rank": i + 1, "similarity": round(1 - d, 4), "text": doc,
             **{k: md.get(k) for k in ("post_id", "title", "venue", "year", "url")}}
            for i, (doc, md, d) in enumerate(zip(res["documents"][0], res["metadatas"][0], res["distances"][0]))
        ]
        examples.append({"query": q, "top_k": cfg["top_k"], "collection": name, "results": hits})
        log.info("QUERY: %s", q)
        for h in hits:
            log.info("  %d. sim=%.3f [%s %s] %s", h["rank"], h["similarity"], h["venue"], h["year"], h["title"][:100])
    (out_dir / "retrieval_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False))

    # File-based copy of the index for serverless readers (api on Cloud Run, which has no Chroma server).
    # Written under out_dir = data/rag/<sid>/, so the remote.push(f"rag/{snapshot_id}") below (which walks the
    # directory) uploads it with the rest of the snapshot: no extra push, nothing to configure. Happens on every
    # run, also when the server collection was reused, because each snapshot must be complete on its own.
    # RAG_EXPORT_EMBEDDED=0 skips it where every reader uses the Chroma server (`just demo`: ~15 min saved on a laptop).
    n_emb = None
    if os.environ.get("RAG_EXPORT_EMBEDDED", "1") != "0":
        t0 = time.time()
        n_emb = export_embedded(col, out_dir / EMBEDDED_DIR, name)
        log.info("exported %d chunks to %s in %.1fs", n_emb, out_dir / EMBEDDED_DIR, time.time() - t0)
    else:
        log.info("RAG_EXPORT_EMBEDDED=0: no file-based copy of the index (readers use the Chroma server)")

    # embedding_backend / embedding_model as actually used (EMBEDDING_BACKEND may override the config): the api
    # builds its query encoder from these, not from its own config, so index and query encoder always match
    m = Manifest(snapshot_id=snapshot_id, stage="rag",
                 params={**cfg, "embedding_backend": embedder.backend, "embedding_model": embedder.model_name,
                         "embedding": embedder.name, "embedding_model_sha256": model_sha,
                         "collection_name": name, "rag_code_version": RAG_CODE_VERSION,
                         "kb_files": [{"name": f.name, "sha256": file_sha256(f)} for f in files]})
    for f in ("papers.parquet", "chunks.parquet", "retrieval_examples.json"):
        m.add_file(out_dir / f, rows=len(papers) if f == "papers.parquet" else len(chunks) if f == "chunks.parquet" else len(examples))
    m.metrics = {"papers": len(papers), "chunks": len(chunks), "collection_count": col.count(),
                 "embedded_dir": EMBEDDED_DIR if n_emb is not None else None, "embedded_count": n_emb,
                 "papers_by_venue": papers.groupby("venue").size().to_dict(),
                 "kb_fingerprint": fp, "reused_from": reused_from}
    write_manifest(m)
    set_latest("rag", snapshot_id)
    remote.push(f"rag/{snapshot_id}", "rag/LATEST")
    log.info("done.")


if __name__ == "__main__":
    main()
