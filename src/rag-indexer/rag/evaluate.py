"""Offline retrieval evaluation of the paper knowledge base (RAG track, MS3+).

MS2 only had retrieval_examples.json: a few queries and their top-5 hits, judged by eye. This script measures
retrieval quality with numbers, so chunking / embedding choices are decisions backed by an experiment.

Test set (no manual labelling needed to start)
    Known-item queries built from papers sampled from the knowledge base; the paper a query was built from is
    its one relevant answer.
      title             the paper title (easy; a sanity check / upper bound)
      keywords          the 5 most distinctive TF-IDF terms of the abstract (looks like a topic's c-TF-IDF
                        keywords, which is what /explain retrieves with)
      explain_template  the same keywords in the exact production query format of /explain:
                        "Why are researchers discussing k1 k2 k3 k4 k5?"  (does the wrapper help or hurt?)
      custom            optional hand-written or LLM-written questions: --questions questions.csv
                        (columns paper_id, question); use this to grow a human-checked set over time
    Limitation: keywords come from the abstract that is also indexed, so known-item scores are optimistic for
    absolute quality; they are reliable for COMPARING variants on the same queries.

Metrics (paper level: chunks are max-pooled to their paper, as a reader sees papers, not chunks)
    recall@1/5/10, MRR@10, nDCG@10 with 95 % bootstrap intervals, plus
    dup@5   share of the top-5 CHUNK slots taken by a second chunk of an already listed paper (the api returns
            chunks, so a duplicate wastes one of the k evidence slots)
    top-1 similarity of hits vs misses: the basis for the confidence thresholds in api/grounding.py
            (EXPLAIN_SIM_MEDIUM / EXPLAIN_SIM_HIGH)

Variants (compared on the same queries; exact search in numpy, which equals Chroma's HNSW up to its small
approximation error):
    baseline      the rag config in configs/pipeline.yaml (MiniLM, 200-word chunks, overlap 40, title + abstract)
    small_chunks  100-word chunks, overlap 20
    no_title      abstract only (MS2 embeds "title. abstract")
    bge_small     BAAI/bge-small-en-v1.5 (same 384 dims and ONNX runtime as MiniLM)
    tfidf         lexical baseline (TF-IDF + SVD, the offline backend)

Run
    just rag-eval                                   # inside the rag container (see docs/rag_eval.md)
    uv run python -m rag.evaluate --n-papers 300 --variants baseline,small_chunks,no_title,bge_small,tfidf

Input : data/rag/<sid>/papers.parquet   (rag/LATEST, or SNAPSHOT_ID)
Output: data/rag/<sid>/eval/retrieval_eval.json   summary per variant x query type (+ config, seed, sizes)
        data/rag/<sid>/eval/per_query.parquet     one row per variant x query: rank of the relevant paper, sims
        data/experiments/rag_eval.jsonl           one line per variant x query type (MS2 experiment-log style)
        W&B run "rag_eval-<sid>" when WANDB_API_KEY is set (rp_common.tracking)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from rp_common import DATA_ROOT, get_logger, load_config, remote
from rp_common.embeddings import Embedder
from rp_common.tracking import Tracker

from rag.main import chunk_text

log = get_logger("rag_eval")

QUERY_TYPES = ("title", "keywords", "explain_template")
KS = (1, 5, 10)


# ----------------------------------------------------------------------------------------------- variants
@dataclass(frozen=True)
class Variant:
    name: str
    backend: str
    model: str
    chunk_words: int
    chunk_overlap: int
    with_title: bool = True


def variants_from_config(cfg: dict) -> dict[str, Variant]:
    base = Variant("baseline", cfg["embedding_backend"], cfg["embedding_model"], cfg["chunk_words"],
                   cfg["chunk_overlap"], True)
    return {
        "baseline": base,
        "small_chunks": Variant("small_chunks", base.backend, base.model, 100, 20, True),
        "no_title": Variant("no_title", base.backend, base.model, base.chunk_words, base.chunk_overlap, False),
        "bge_small": Variant("bge_small", "fastembed", "BAAI/bge-small-en-v1.5", base.chunk_words,
                             base.chunk_overlap, True),
        "tfidf": Variant("tfidf", "tfidf", "tfidf-svd", base.chunk_words, base.chunk_overlap, True),
    }


# ----------------------------------------------------------------------------------------------- test set
def keyword_table(papers: pd.DataFrame, n_kw: int = 5) -> list[list[str]]:
    """Top TF-IDF unigrams of each paper's title + abstract, fitted on the whole knowledge base (so the terms
    are distinctive for the paper, like c-TF-IDF keywords are for a topic)."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    docs = (papers["title"] + ". " + papers["abstract"]).tolist()
    vec = TfidfVectorizer(stop_words="english", min_df=2, max_df=0.3, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b")
    try:
        X = vec.fit_transform(docs)
    except ValueError:  # tiny corpus: min_df=2 leaves no vocabulary
        vec = TfidfVectorizer(stop_words="english", token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]{2,}\b")
        X = vec.fit_transform(docs)
    vocab = np.array(vec.get_feature_names_out())
    out = []
    for i in range(X.shape[0]):
        row = X.getrow(i)
        top = row.indices[np.argsort(-row.data)[:n_kw]]
        out.append(vocab[top].tolist())
    return out


def build_queries(papers: pd.DataFrame, n_papers: int, seed: int, types=QUERY_TYPES,
                  custom: pd.DataFrame | None = None) -> pd.DataFrame:
    """Sample papers (stratified by venue, so each conference is represented) and build their queries."""
    papers = papers.reset_index(drop=True)
    n = min(n_papers, len(papers))
    frac = n / len(papers)
    picked = [g.sample(max(1, round(len(g) * frac)), random_state=seed).index
              for _, g in papers.groupby("venue", sort=True)]
    sample = papers.loc[np.concatenate(picked)].head(n)
    kws = keyword_table(papers)
    rows = []
    for idx, p in sample.iterrows():
        kw = kws[idx]
        q = {"title": p["title"],
             "keywords": " ".join(kw),
             "explain_template": f"Why are researchers discussing {' '.join(kw)}?"}
        for t in types:
            if q.get(t, "").strip():
                rows.append({"paper_id": p["paper_id"], "venue": p["venue"], "qtype": t, "query": q[t]})
    if custom is not None and len(custom):
        known = set(papers["paper_id"])
        c = custom[custom["paper_id"].isin(known)]
        if len(c) < len(custom):
            log.warning("%d custom questions point at papers not in the knowledge base -> skipped",
                        len(custom) - len(c))
        venue = papers.set_index("paper_id")["venue"]
        rows += [{"paper_id": r.paper_id, "venue": venue[r.paper_id], "qtype": "custom", "query": r.question}
                 for r in c.itertuples()]
    qs = pd.DataFrame(rows)
    qs.insert(0, "qid", range(len(qs)))
    return qs


# ----------------------------------------------------------------------------------------------- index
def chunk_corpus(papers: pd.DataFrame, v: Variant) -> pd.DataFrame:
    """Same chunking as rag.main.make_chunks (chunk_text on "title. abstract"), optionally without the title."""
    rows = []
    for p in papers.itertuples(index=False):
        text = f"{p.title}. {p.abstract}" if v.with_title else p.abstract
        for c in chunk_text(text, v.chunk_words, v.chunk_overlap):
            rows.append((p.paper_id, c))
    return pd.DataFrame(rows, columns=["paper_id", "text"])


def _normalize(m: np.ndarray) -> np.ndarray:
    return m / np.clip(np.linalg.norm(m, axis=1, keepdims=True), 1e-12, None)


def embed_corpus(chunks: pd.DataFrame, v: Variant, cache_dir) -> tuple[Embedder, np.ndarray]:
    emb = Embedder(v.backend, v.model)
    # EMBEDDING_BACKEND in the environment overrides every variant inside Embedder; refuse instead of silently
    # comparing tfidf with tfidf under five names
    if emb.backend != v.backend:
        raise SystemExit(f"EMBEDDING_BACKEND={emb.backend} overrides variant {v.name} ({v.backend}); unset it")
    emb.fit(chunks["text"].tolist())  # no-op for fastembed
    key = hashlib.sha1((emb.name + "|" + "\n".join(chunks["text"])).encode()).hexdigest()[:16]
    path = cache_dir / f"{v.name}-{key}.npy"
    if v.backend == "fastembed" and path.exists():  # tfidf is refitted anyway (cheap), so only cache fastembed
        return emb, np.load(path)
    t0 = time.time()
    vecs = _normalize(emb.embed(chunks["text"].tolist()))
    log.info("[%s] embedded %d chunks with %s in %.1fs", v.name, len(chunks), emb.name, time.time() - t0)
    if v.backend == "fastembed":
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.save(path, vecs)
    return emb, vecs


# ----------------------------------------------------------------------------------------------- scoring
def rank_queries(qvecs: np.ndarray, cvecs: np.ndarray, chunk_paper: np.ndarray, targets: list[str],
                 k: int = 10, batch: int = 256) -> pd.DataFrame:
    """For each query: rank of its relevant paper among the top-k PAPERS (None if absent), top-1 similarity,
    whether top-1 is the right paper, and dup@5 over the raw top-5 chunks (what the api returns)."""
    out = []
    n_chunks = len(chunk_paper)
    # enough chunks to fill k distinct papers even when papers have several chunks
    take = min(n_chunks, k * 4)
    for s in range(0, len(qvecs), batch):
        sims = qvecs[s:s + batch] @ cvecs.T
        top = np.argpartition(-sims, take - 1, axis=1)[:, :take] if take < n_chunks else np.tile(
            np.arange(n_chunks), (len(sims), 1))
        for j in range(len(sims)):
            order = top[j][np.argsort(-sims[j, top[j]])]
            papers, seen = [], set()
            for c in order:
                pid = chunk_paper[c]
                if pid not in seen:
                    seen.add(pid)
                    papers.append((pid, float(sims[j, c])))
                if len(papers) == k:
                    break
            ids = [p for p, _ in papers]
            target = targets[s + j]
            first5 = [chunk_paper[c] for c in order[:5]]
            out.append({"rank": ids.index(target) + 1 if target in ids else None,
                        "top1_sim": papers[0][1], "top1_hit": ids[0] == target,
                        "dup_at5": 1 - len(set(first5)) / len(first5)})
    return pd.DataFrame(out)


def metrics(ranks: pd.Series) -> dict:
    r = ranks.astype("float")  # NaN = not in top 10
    m = {f"recall@{k}": float((r <= k).mean()) for k in KS}
    m["mrr@10"] = float((1 / r).fillna(0).mean())
    m["ndcg@10"] = float((1 / np.log2(r + 1)).fillna(0).mean())  # one relevant paper -> IDCG = 1
    return m


def bootstrap_ci(ranks: pd.Series, n_boot: int = 1000, seed: int = 0) -> dict:
    """95 % percentile intervals over queries: with a few hundred queries a 2-point difference can be noise,
    so variants are compared with their intervals, not their point estimates alone."""
    rng = np.random.default_rng(seed)
    r = ranks.astype("float").to_numpy()
    boots = {"recall@5": [], "mrr@10": []}
    for _ in range(n_boot):
        s = r[rng.integers(0, len(r), len(r))]
        boots["recall@5"].append(np.mean(s <= 5))
        boots["mrr@10"].append(np.mean(np.nan_to_num(1 / s)))
    return {f"{k}_ci95": [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in boots.items()}


def similarity_profile(df: pd.DataFrame) -> dict:
    """Top-1 similarity when the top-1 paper is right vs wrong: where should /explain stop trusting retrieval?"""
    q = lambda s: [round(float(x), 3) for x in s.quantile([0.1, 0.25, 0.5, 0.75, 0.9])] if len(s) else None  # noqa: E731
    return {"quantiles": [0.1, 0.25, 0.5, 0.75, 0.9],
            "top1_sim_hit": q(df.loc[df["top1_hit"], "top1_sim"]),
            "top1_sim_miss": q(df.loc[~df["top1_hit"], "top1_sim"])}


def evaluate(papers: pd.DataFrame, queries: pd.DataFrame, variants: list[Variant], cache_dir,
             k: int = 10, n_boot: int = 1000, seed: int = 0) -> tuple[list[dict], pd.DataFrame]:
    summary, per_query = [], []
    for v in variants:
        chunks = chunk_corpus(papers, v)
        emb, cvecs = embed_corpus(chunks, v, cache_dir)
        qvecs = _normalize(emb.embed(queries["query"].tolist()))
        res = rank_queries(qvecs, cvecs, chunks["paper_id"].to_numpy(), queries["paper_id"].tolist(), k=k)
        res = pd.concat([queries.reset_index(drop=True), res], axis=1).assign(variant=v.name)
        per_query.append(res)
        for qtype, g in [("all", res), *res.groupby("qtype")]:
            row = {"variant": v.name, "qtype": qtype, "n_queries": len(g), **asdict(v),
                   "n_chunks": len(chunks), "chunks_per_paper": round(len(chunks) / len(papers), 2),
                   **{m: round(x, 4) for m, x in metrics(g["rank"]).items()},
                   **bootstrap_ci(g["rank"], n_boot, seed),
                   "dup@5": round(float(g["dup_at5"].mean()), 4),
                   "similarity": similarity_profile(g)}
            summary.append(row)
        best = next(r for r in summary if r["variant"] == v.name and r["qtype"] == "all")
        log.info("[%s] recall@5=%.3f %s  mrr@10=%.3f  dup@5=%.3f  (%d queries, %d chunks)", v.name,
                 best["recall@5"], best["recall@5_ci95"], best["mrr@10"], best["dup@5"], len(res), len(chunks))
    return summary, pd.concat(per_query, ignore_index=True)


def print_table(summary: list[dict]) -> str:
    df = pd.DataFrame(summary)
    t = df.pivot_table(index="variant", columns="qtype", values="mrr@10", sort=False).round(3)
    r5 = df[df.qtype == "all"].set_index("variant")[["recall@1", "recall@5", "recall@10", "mrr@10", "ndcg@10",
                                                      "recall@5_ci95", "dup@5"]]
    return ("MRR@10 by query type\n" + t.to_string() + "\n\nAll query types\n" + r5.to_string())


# ----------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n-papers", type=int, default=300, help="papers sampled to build queries from")
    ap.add_argument("--variants", default="baseline,small_chunks,no_title,bge_small,tfidf")
    ap.add_argument("--query-types", default=",".join(QUERY_TYPES))
    ap.add_argument("--questions", help="CSV with paper_id,question: extra hand-written / LLM-written queries")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--bootstrap", type=int, default=1000)
    args = ap.parse_args(argv)

    cfg = load_config()["rag"]
    sid = (remote.pull_latest("rag") if remote.enabled() else None) or os.environ.get("SNAPSHOT_ID")
    if not sid:
        sid = (DATA_ROOT / "rag" / "LATEST").read_text().strip()
    remote.pull(f"rag/{sid}/papers.parquet")
    papers = pd.read_parquet(DATA_ROOT / "rag" / sid / "papers.parquet")
    if papers.empty:
        raise SystemExit("knowledge base is empty: nothing to evaluate")

    all_variants = variants_from_config(cfg)
    unknown = [v for v in args.variants.split(",") if v not in all_variants]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; choose from {list(all_variants)}")
    variants = [all_variants[v] for v in args.variants.split(",")]
    custom = pd.read_csv(args.questions) if args.questions else None
    queries = build_queries(papers, args.n_papers, args.seed, tuple(args.query_types.split(",")), custom)
    log.info("snapshot %s: %d papers, %d queries (%s)", sid, len(papers), len(queries),
             queries["qtype"].value_counts().to_dict())

    tracker = Tracker("rag_eval", sid, config={"n_papers": args.n_papers, "seed": args.seed, "k": args.k,
                                               "variants": args.variants, "query_types": args.query_types})
    summary, per_query = evaluate(papers, queries, variants, DATA_ROOT / "rag" / "eval_cache", k=args.k,
                                  n_boot=args.bootstrap, seed=args.seed)

    out_dir = DATA_ROOT / "rag" / sid / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"snapshot_id": sid, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "n_papers_kb": len(papers), "n_queries": len(queries), "seed": args.seed, "k": args.k,
              "git_commit": os.environ.get("GIT_COMMIT", "unknown"), "results": summary}
    (out_dir / "retrieval_eval.json").write_text(json.dumps(report, indent=2, default=str))
    per_query.to_parquet(out_dir / "per_query.parquet", index=False)
    exp = DATA_ROOT / "experiments" / "rag_eval.jsonl"
    exp.parent.mkdir(parents=True, exist_ok=True)
    with exp.open("a") as f:
        for row in summary:
            f.write(json.dumps({"snapshot_id": sid, "created_at": report["created_at"], **row}, default=str) + "\n")
    remote.push(f"rag/{sid}/eval")

    flat = [{k: v for k, v in r.items() if not isinstance(v, (dict, list))} for r in summary]
    tracker.table("rag_eval/results", flat)
    tracker.summary({f"{r['variant']}/{r['qtype']}/{m}": r[m] for r in summary for m in ("recall@5", "mrr@10")})
    tracker.finish()
    table = print_table(summary)
    log.info("\n%s", table)
    print(table)
    return report


if __name__ == "__main__":
    main()
