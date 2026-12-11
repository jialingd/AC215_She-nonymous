"""Compare rag indexes built with different encoders (MS5, docs/experiments.md Experiment 4, "Serving").

Each --index is a rag snapshot folder (manifest.json, papers.parquet, chroma/), e.g. the served one pulled from the
bucket and one rebuilt locally with the fine-tuned model. The query encoder of every index is the model its manifest
names (as in api.main.query_encoder); a local export is opened from <data root>/<model path>, the data root being the
folder that holds rag/<sid>/.

  1. recall@k: held-out papers (year > --train-until, i.e. never seen by the fine-tuning) are queried by
     a) their title, b) a keyword version of the title (embtune.keywordize, the tuning's own query style),
     c) the paper's author keywords (from the KB files, --kb: not in the indexed text, never used in training,
     closest to the topic keyword lists the api sends), d) the author keywords in the /explain question
     ("Why are researchers discussing ...?"). A hit = any chunk of the paper among the top k of the whole index
     (exact search over the stored vectors). Caveat for a) and b): the indexed chunk starts with the title.
  2. /explain evidence: the top-k papers for the /explain query of the first --topics topics of a trends.json, with
     the overlap between indexes and the share of papers that contain one of the topic's top-5 keywords.
  3. /api/search: the top-k papers for a few free-text queries.

Run (rag-indexer environment, no bucket access needed once the folders are local):
  uv run --locked --project src/rag-indexer python scripts/compare_rag_encoders.py \\
      --index base=<data>/rag/<sid> --index ft=<data2>/rag/<sid2> \\
      --topics <data>/topics/<tsid>/topics.json --trends <data>/trends/<tsid>/trends.json --out results.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SEARCHES = [
    "Which new methods scale inference-time reasoning in language models?",
    "What is known about diffusion models for text generation?",
    "mixture of experts routing load balancing",
    "LLM agents tool use benchmark",
    "graph neural networks for molecules",
    "vision language models hallucination",
]
STOP = set("""a an the of for and or in on with to from by via at as is are be using towards toward into over under
through without between beyond across about against among within your our its their this that these those we you it
can do does how what when where which who why not no vs versus than more less new""".split())


def keywordize(title: str, n: int = 6) -> str:
    """Same as embtune.main.keywordize (copied: the tuner's environment has PyTorch, this one has not)."""
    return " ".join([w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", title.lower()) if w not in STOP][:n])


class Index:
    def __init__(self, name: str, folder: Path):
        import chromadb
        from rp_common.embeddings import Embedder, is_local_model

        self.name, self.folder = name, folder
        self.manifest = json.loads((folder / "manifest.json").read_text())
        p = self.manifest["params"]
        model = p.get("embedding_model") or "sentence-transformers/all-MiniLM-L6-v2"
        data_root = folder.parents[1]
        self.emb = Embedder(p.get("embedding_backend") or "fastembed", model,
                            model_dir=data_root / model if is_local_model(model) else None)
        if p.get("embedding_model_sha256") and self.emb.model_sha256() != p["embedding_model_sha256"]:
            raise SystemExit(f"{name}: {self.emb.model_dir}/model.onnx is not the model that built {folder}")
        self.col = chromadb.PersistentClient(path=str(folder / "chroma")).get_collection(p["collection_name"])
        self.papers = pd.read_parquet(folder / "papers.parquet")
        self._vecs = None

    @property
    def label(self) -> str:
        p = self.manifest["params"]
        max_len = ""
        if self.emb.model_dir and (self.emb.model_dir / "onnx_export.json").exists():
            max_len = f", {json.loads((self.emb.model_dir / 'onnx_export.json').read_text())['max_length']} tokens"
        return f"{self.name}: {p.get('embedding_model')}{max_len} ({p['collection_name']})"

    def vectors(self):
        """(ids, paper ids, unit vectors) of every chunk, read once from the collection."""
        if self._vecs is None:
            ids, pids, vecs = [], [], []
            n = self.col.count()
            for off in range(0, n, 5000):
                r = self.col.get(include=["embeddings", "metadatas"], limit=5000, offset=off)
                ids += r["ids"]
                pids += [m["post_id"] for m in r["metadatas"]]
                vecs.append(np.asarray(r["embeddings"], dtype=np.float32))
            v = np.vstack(vecs)
            self._vecs = (ids, np.asarray(pids), v / np.linalg.norm(v, axis=1, keepdims=True))
        return self._vecs

    def query(self, q: str, k: int) -> list[dict]:
        """What api.main.retrieve() returns: HNSW top-k with cosine similarity."""
        res = self.col.query(query_embeddings=[self.emb.embed([q])[0].tolist()], n_results=k,
                             include=["documents", "metadatas", "distances"])
        return [{"post_id": m["post_id"], "title": m["title"], "venue": m.get("venue"), "year": m.get("year"),
                 "similarity": round(1 - d, 4), "text": doc}
                for doc, m, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def recall(index: Index, queries: list[str], targets: list[str], ks=(1, 5, 10)) -> dict:
    _, pids, v = index.vectors()
    q = index.emb.embed(queries)
    q = q / np.linalg.norm(q, axis=1, keepdims=True)
    out = {f"recall@{k}": 0 for k in ks}
    rr = []
    for i in range(0, len(queries), 256):
        s = q[i:i + 256] @ v.T                                # (b, n_chunks)
        top = np.argsort(-s, axis=1)[:, :200]
        for row, t in zip(top, targets[i:i + 256]):
            ranks = [j for j, c in enumerate(dict.fromkeys(pids[row])) if c == t]  # rank among distinct papers
            r = ranks[0] + 1 if ranks else 10**6
            rr.append(1 / r if r < 10**6 else 0.0)
            for k in ks:
                out[f"recall@{k}"] += r <= k
    n = len(queries)
    return {**{k: round(v / n, 4) for k, v in out.items()}, "mrr@200": round(float(np.mean(rr)), 4), "n": n}


def has_keyword(text: str, keywords: list[str]) -> bool:
    t = text.lower()
    return any(re.search(rf"\b{re.escape(k.lower())}\b", t) for k in keywords if k.strip())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", action="append", required=True, help="name=<rag snapshot folder>; the first is 'before'")
    ap.add_argument("--kb", type=Path, help="kb/raw folder (author keywords per paper_id)")
    ap.add_argument("--topics", type=Path)
    ap.add_argument("--trends", type=Path)
    ap.add_argument("--n-topics", type=int, default=12)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--train-until", type=int, default=2024)
    ap.add_argument("--n-heldout", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    idx = [Index(name, Path(folder)) for name, folder in (spec.split("=", 1) for spec in a.index)]
    out = {"indexes": {i.name: {"label": i.label, "manifest_params": {k: i.manifest["params"].get(k) for k in (
        "embedding_model", "embedding_model_sha256", "collection_name")}, "chunks": i.col.count()} for i in idx}}
    for i in idx:
        print(i.label, i.col.count(), "chunks")

    # 1. recall@k on held-out papers (same papers in every index: the knowledge base is the same)
    papers = idx[0].papers
    held = papers[pd.to_numeric(papers["year"], errors="coerce") > a.train_until]
    held = held[held["title"].str.len() >= 10]
    styles_src = {}
    if a.kb:
        kb = pd.concat([pd.read_parquet(f, columns=["paper_id", "keywords"]) for f in sorted(a.kb.rglob("*.parquet"))])
        kw = {pid: [str(k) for k in v][:5] for pid, v in zip(kb["paper_id"], kb["keywords"])
              if v is not None and len(v) >= 2}
        held = held[held["paper_id"].isin(kw)]
        styles_src["author_kw"] = lambda h: [" ".join(kw[p]) for p in h["paper_id"]]
        styles_src["author_kw_question"] = lambda h: [f"Why are researchers discussing {' '.join(kw[p])}?"
                                                      for p in h["paper_id"]]
    held = held.sample(n=min(a.n_heldout, len(held)), random_state=a.seed)
    styles = {"title": held["title"].tolist(), "title_keywords": [keywordize(t) or t for t in held["title"]],
              **{k: f(held) for k, f in styles_src.items()}}
    out["recall"] = {"n_heldout": len(held), "years": sorted(held["year"].astype(int).unique().tolist())}
    for style, qs in styles.items():
        for i in idx:
            t0 = time.time()
            out["recall"].setdefault(style, {})[i.name] = recall(i, qs, held["paper_id"].tolist())
            print(f"recall {style:16s} {i.name:6s} {out['recall'][style][i.name]} ({time.time() - t0:.0f}s)")

    # 2. /explain evidence for the dashboard's top topics
    if a.topics and a.trends:
        topics = {t["topic_id"]: t for t in json.loads(a.topics.read_text())}
        ranked = [t["topic_id"] for t in json.loads(a.trends.read_text())["topics"]][:a.n_topics]
        rows = []
        for tid in ranked:
            kw = topics[tid]["keywords"]
            q = f"Why are researchers discussing {' '.join(kw[:5])}?"
            hits = {i.name: i.query(q, a.k) for i in idx}
            row = {"topic_id": tid, "label": topics[tid]["label"], "query": q, "results": {}}
            for i in idx:
                h = hits[i.name]
                row["results"][i.name] = {
                    "mean_similarity": round(float(np.mean([x["similarity"] for x in h])), 4),
                    "keyword_hit": round(float(np.mean([has_keyword(x["text"], kw[:5]) for x in h])), 2),
                    "overlap_with_first": len({x["post_id"] for x in h} & {x["post_id"] for x in hits[idx[0].name]}),
                    "titles": [f"{x['title']} ({x['venue']} {x['year']}, {x['similarity']:.3f})" for x in h]}
            rows.append(row)
        out["explain"] = rows
        for i in idx:
            r = [x["results"][i.name] for x in rows]
            out.setdefault("explain_summary", {})[i.name] = {
                "mean_similarity": round(float(np.mean([x["mean_similarity"] for x in r])), 4),
                "keyword_hit": round(float(np.mean([x["keyword_hit"] for x in r])), 3),
                "overlap_with_first": round(float(np.mean([x["overlap_with_first"] for x in r])), 2)}
        print("explain", out["explain_summary"])

    # 3. /api/search
    out["search"] = [{"query": q, "results": {i.name: [f"{x['title']} ({x['similarity']:.3f})" for x in i.query(q, 3)]
                                             for i in idx}} for q in SEARCHES]
    a.out.write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print("wrote", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
