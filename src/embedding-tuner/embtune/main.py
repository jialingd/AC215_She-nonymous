"""embedding-tuner: fine-tune the MiniLM retrieval encoder on the paper knowledge base (MS3, fine-tuning).

Input : data/rag/<snapshot_id>/papers.parquet      the normalized knowledge base written by the rag stage
Output: data/models/embedding/<snapshot_id>/
            minilm-ft/                              the fine-tuned sentence-transformers model (config + weights)
            metrics.json                            recall@k / MRR of the base and the fine-tuned model
            manifest.json                           params, parent snapshot, metrics (rp_common.Manifest)

Why fine-tune this model and not the LLM
----------------------------------------
`/api/topics/{id}/explain` retrieves papers with the generic `all-MiniLM-L6-v2` encoder and asks Gemini to explain
the trend from them. Retrieval quality bounds explanation quality: a paper the retriever misses never reaches the
prompt. Fine-tuning the encoder on our own papers is cheap (22M parameters, CPU, minutes) and measurable, whereas
fine-tuning Gemini needs paid Vertex AI tuning and labelled explanations we do not have.

Training signal (no labels needed)
----------------------------------
Every paper gives one (query, document) pair: the title (or a keyword version of it, see keywordize()) is the query
and the abstract is the document. The loss is the standard in-batch-negatives contrastive loss
(MultipleNegativesRankingLoss / InfoNCE): in a batch of B pairs, each query must rank its own abstract above the
other B-1 abstracts. The keyword queries matter because the api queries the index with a topic's keywords, not with
a sentence.

Evaluation (before vs after, same held-out set)
-----------------------------------------------
Time-ordered split, as elsewhere in the project: train on papers published up to `train_until_year`, evaluate on
later papers (new venues' years are never seen in training). For every held-out paper the query must find the
paper's own abstract among all held-out abstracts: recall@1 / @5 / @10 and MRR, for title queries and for keyword
queries. The same numbers are computed with the base model first, so the W&B run and metrics.json show the gain.

Run: python -m embtune.main --snapshot-id <rag snapshot id>      (just tune-embedding <sid>, just train-vertex --stage embedding)
Env : EMBTUNE_<PARAM>=<value> overrides any key of configs/pipeline.yaml -> embedding_tune (e.g. EMBTUNE_EPOCHS=2).
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rp_common import (
    DATA_ROOT,
    Manifest,
    get_logger,
    load_config,
    remote,
    resolve_snapshot,
    set_latest,
    stage_dir,
    write_manifest,
)
from rp_common.tracking import Tracker

log = get_logger("embtune")

STAGE = "models/embedding"          # output folder under DATA_ROOT and in the bucket
MODEL_DIR = "minilm-ft"
MODEL_VERSION = "embtune-v1"        # bump when the pair construction or the loss changes

DEFAULTS = {
    "base_model": "sentence-transformers/all-MiniLM-L6-v2",   # must match rag.embedding_model
    "train_until_year": 2024,       # train <= this year, evaluate on later papers (time-ordered split)
    "max_train_pairs": 20000,       # cap for a ~20-minute CPU run; 0 = all
    "max_eval_papers": 3000,        # held-out papers (= corpus size for recall@k); 0 = all
    "keyword_query_frac": 0.5,      # share of training queries that are keyword lists instead of titles
    "keyword_count": 6,
    "epochs": 1,
    "batch_size": 32,               # also the number of in-batch negatives
    "lr": 2e-5,
    "warmup_ratio": 0.1,
    "max_seq_length": 128,          # tokens; an abstract chunk is ~200 words but the first 128 tokens carry the topic
    "scale": 20.0,                  # InfoNCE temperature (1 / 0.05), the sentence-transformers default
    "min_abstract_words": 30,
    "eval_k": [1, 5, 10],
    "seed": 42,
}

# tokens dropped when a title is turned into a keyword query (tiny list on purpose: the api's topic keywords are
# content words, this only strips the glue words of a title)
STOPWORDS = set("""a an the of for and or in on with to from by via at as is are be using towards toward
into over under through without between beyond across about against among within your our its their this that
these those we you it can do does how what when where which who why not no vs versus than more less new
""".split())


# --------------------------------------------------------------------------- config
def apply_env_overrides(cfg: dict) -> dict:
    """EMBTUNE_EPOCHS=2 -> cfg["epochs"] = 2 (typed like the default), so `just train-vertex --env` can run variants."""
    out = dict(cfg)
    for key, default in DEFAULTS.items():
        raw = os.environ.get(f"EMBTUNE_{key.upper()}")
        if raw is None or raw == "":
            continue
        if isinstance(default, bool):
            out[key] = raw.lower() in ("1", "true", "yes")
        elif isinstance(default, int):
            out[key] = int(raw)
        elif isinstance(default, float):
            out[key] = float(raw)
        elif isinstance(default, list):
            out[key] = [int(x) for x in raw.split(",") if x.strip()]
        else:
            out[key] = raw
    return out


def load_stage_config() -> dict:
    cfg = {**DEFAULTS, **(load_config().get("embedding_tune") or {})}
    return apply_env_overrides(cfg)


# --------------------------------------------------------------------------- pairs
def keywordize(title: str, n: int = 6) -> str:
    """'Diffusion Models Beat GANs on Image Synthesis' -> 'diffusion models beat gans image synthesis'.

    Mimics the api's queries: a topic is searched with its keyword list, not with a sentence. Order is kept (the
    first words of a title are usually the method), stop words and punctuation go."""
    words = [w for w in re.findall(r"[a-z0-9][a-z0-9\-]+", title.lower()) if w not in STOPWORDS]
    return " ".join(words[:n])


def make_pairs(papers: pd.DataFrame, min_abstract_words: int) -> pd.DataFrame:
    """One (paper_id, year, title, abstract) row per usable paper: both texts present, abstract long enough,
    and no two papers with the same title (a duplicate would be a false negative in the in-batch loss)."""
    df = papers[["paper_id", "title", "abstract", "year"]].copy()
    df["title"] = df["title"].fillna("").astype(str).str.strip()
    df["abstract"] = df["abstract"].fillna("").astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").fillna(0).astype(int)
    ok = (df["title"].str.len() >= 10) & (df["abstract"].str.split().str.len() >= min_abstract_words)
    df = df[ok].drop_duplicates("title").drop_duplicates("paper_id")
    return df.reset_index(drop=True)


def split_by_year(pairs: pd.DataFrame, train_until_year: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Train on papers up to `train_until_year`, hold out the later ones. If the knowledge base has no later
    papers (e.g. a test fixture) fall back to a seeded 80/20 random split, and say so."""
    train = pairs[pairs["year"] <= train_until_year]
    held = pairs[pairs["year"] > train_until_year]
    if len(train) == 0 or len(held) == 0:
        log.warning("no time split possible (years: %s) -> random 80/20 split", sorted(pairs["year"].unique()))
        shuffled = pairs.sample(frac=1.0, random_state=seed)
        cut = max(1, int(0.8 * len(shuffled)))
        train, held = shuffled.iloc[:cut], shuffled.iloc[cut:]
    return train.reset_index(drop=True), held.reset_index(drop=True)


def training_examples(train: pd.DataFrame, keyword_frac: float, keyword_count: int, seed: int) -> list[tuple[str, str]]:
    """(query, abstract) tuples; a seeded share of the queries are keyword lists instead of full titles."""
    rng = np.random.default_rng(seed)
    out = []
    for t, a in zip(train["title"], train["abstract"]):
        q = keywordize(t, keyword_count) if rng.random() < keyword_frac else t
        out.append((q or t, a))
    return out


# --------------------------------------------------------------------------- evaluation
def retrieval_metrics(q: np.ndarray, d: np.ndarray, ks: list[int]) -> dict[str, float]:
    """q[i] must retrieve d[i] among all rows of d (unit-norm vectors -> cosine = dot product).
    Returns recall@k for every k and the mean reciprocal rank."""
    scores = q @ d.T                                           # (n, n)
    own = np.diag(scores)
    # rank of the true document = number of documents scoring strictly higher (+1); ties count against us
    ranks = (scores > own[:, None]).sum(axis=1) + 1
    out = {f"recall@{k}": float((ranks <= k).mean()) for k in ks}
    out["mrr"] = float((1.0 / ranks).mean())
    out["n"] = int(len(ranks))
    return out


def evaluate(model, held: pd.DataFrame, cfg: dict, batch_size: int = 64) -> dict[str, dict[str, float]]:
    """Both query styles against the same held-out corpus of abstracts."""
    docs = model.encode(held["abstract"].tolist(), batch_size=batch_size, normalize_embeddings=True,
                        convert_to_numpy=True, show_progress_bar=False)
    out = {}
    for style, queries in (("title", held["title"].tolist()),
                           ("keywords", [keywordize(t, cfg["keyword_count"]) or t for t in held["title"]])):
        q = model.encode(queries, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                         show_progress_bar=False)
        out[style] = retrieval_metrics(q, docs, cfg["eval_k"])
    return out


# --------------------------------------------------------------------------- training
def info_nce_loss(q_emb, d_emb, scale: float):
    """In-batch negatives (MultipleNegativesRankingLoss): cross-entropy over the B x B cosine matrix with the
    diagonal as the target. Written out instead of imported so the loop stays explicit and unit-testable."""
    import torch
    import torch.nn.functional as F

    q = F.normalize(q_emb, dim=-1)
    d = F.normalize(d_emb, dim=-1)
    logits = scale * q @ d.T
    labels = torch.arange(len(q), device=logits.device)
    return F.cross_entropy(logits, labels)


def embed_batch(model, texts: list[str]):
    """Differentiable forward pass of a SentenceTransformer (encode() runs under no_grad, so it cannot train).
    sentence-transformers >= 6 renamed tokenize() to preprocess() and may add non-tensor entries to the features."""
    import torch

    features = model.preprocess(texts) if hasattr(model, "preprocess") else model.tokenize(texts)
    features = {k: (v.to(model.device) if isinstance(v, torch.Tensor) else v) for k, v in features.items()}
    return model(features)["sentence_embedding"]


def train(model, examples: list[tuple[str, str]], cfg: dict, tracker: Tracker) -> dict[str, float]:
    """Plain PyTorch loop: AdamW, linear warm-up then linear decay, gradient clipping, one loss value per step
    logged to W&B. Returns the mean loss of the last epoch."""
    import torch

    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    bs = int(cfg["batch_size"])
    steps_per_epoch = max(1, len(examples) // bs)          # drop the last partial batch (fewer negatives)
    total = steps_per_epoch * int(cfg["epochs"])
    warmup = int(cfg["warmup_ratio"] * total)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["lr"]), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / max(1, warmup) if s < warmup else max(0.0, (total - s) / max(1, total - warmup)))
    model.train()
    step, last_epoch_loss, t0 = 0, float("nan"), time.time()
    for epoch in range(int(cfg["epochs"])):
        order = rng.permutation(len(examples))
        losses = []
        for b in range(steps_per_epoch):
            batch = [examples[i] for i in order[b * bs:(b + 1) * bs]]
            loss = info_nce_loss(embed_batch(model, [q for q, _ in batch]), embed_batch(model, [d for _, d in batch]),
                                 float(cfg["scale"]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            losses.append(loss.item())
            tracker.log({"train/loss": loss.item(), "train/lr": sched.get_last_lr()[0], "step": step})
            if step % 20 == 0 or step == total:
                log.info("epoch %d step %d/%d loss=%.4f (%.0fs)", epoch + 1, step, total, loss.item(), time.time() - t0)
        last_epoch_loss = float(np.mean(losses))
        tracker.log({"train/epoch_loss": last_epoch_loss, "epoch": epoch + 1})
    model.eval()
    return {"last_epoch_loss": last_epoch_loss, "steps": total, "train_seconds": round(time.time() - t0, 1)}


# --------------------------------------------------------------------------- main
def main() -> None:
    from rp_common.cli import apply_cli_args
    from sentence_transformers import SentenceTransformer

    apply_cli_args()  # --snapshot-id <rag sid> (Vertex) = SNAPSHOT_ID=<sid> (docker compose)
    cfg = load_stage_config()
    remote.pull_latest("rag")
    snapshot_id = resolve_snapshot("rag")
    remote.pull(f"rag/{snapshot_id}/papers.parquet", f"rag/{snapshot_id}/manifest.json")
    papers_path = DATA_ROOT / "rag" / snapshot_id / "papers.parquet"
    if not papers_path.exists():
        raise FileNotFoundError(f"{papers_path}: run the rag stage first (it writes the knowledge base)")
    out_dir = stage_dir(STAGE, snapshot_id)
    tracker = Tracker("embedding_tune", snapshot_id, config={**cfg, "model_version": MODEL_VERSION})
    tracker.define_step("train/*", "step")

    papers = pd.read_parquet(papers_path)
    pairs = make_pairs(papers, int(cfg["min_abstract_words"]))
    train_df, held = split_by_year(pairs, int(cfg["train_until_year"]), int(cfg["seed"]))
    if cfg["max_train_pairs"] and len(train_df) > cfg["max_train_pairs"]:
        train_df = train_df.sample(n=int(cfg["max_train_pairs"]), random_state=int(cfg["seed"]))
    if cfg["max_eval_papers"] and len(held) > cfg["max_eval_papers"]:
        held = held.sample(n=int(cfg["max_eval_papers"]), random_state=int(cfg["seed"]))
    log.info("snapshot %s: %d papers -> %d pairs; train %d (year <= %s), held-out %d (year > %s)", snapshot_id,
             len(papers), len(pairs), len(train_df), cfg["train_until_year"], len(held), cfg["train_until_year"])
    examples = training_examples(train_df, float(cfg["keyword_query_frac"]), int(cfg["keyword_count"]), int(cfg["seed"]))

    model = SentenceTransformer(cfg["base_model"], device="cpu" if not os.environ.get("EMBTUNE_DEVICE")
                                else os.environ["EMBTUNE_DEVICE"])
    model.max_seq_length = int(cfg["max_seq_length"])
    log.info("base model %s (dim=%d, device=%s)", cfg["base_model"], model.get_sentence_embedding_dimension(), model.device)

    t0 = time.time()
    before = evaluate(model, held, cfg)
    log.info("before: title %s | keywords %s (%.0fs)", before["title"], before["keywords"], time.time() - t0)
    fit = train(model, examples, cfg, tracker)
    after = evaluate(model, held, cfg)
    log.info("after : title %s | keywords %s", after["title"], after["keywords"])

    # ---- outputs: model folder, metrics.json, manifest; one row per (query style, model) in W&B
    model_dir = out_dir / MODEL_DIR
    shutil.rmtree(model_dir, ignore_errors=True)
    model.save(str(model_dir))
    metrics = {"snapshot_id": snapshot_id, "model_version": MODEL_VERSION, "base_model": cfg["base_model"],
               "n_train_pairs": len(examples), "n_eval_papers": len(held), "train_until_year": cfg["train_until_year"],
               "before": before, "after": after, "fit": fit}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    rows = [{"query": style, "model": name, **{k: round(v, 4) if isinstance(v, float) else v for k, v in m[style].items()}}
            for style in ("title", "keywords") for name, m in (("base", before), ("fine-tuned", after))]
    tracker.table("eval/retrieval", rows)
    tracker.summary({f"eval/{style}/{name}/{k}": v for style in ("title", "keywords")
                     for name, m in (("base", before), ("fine-tuned", after)) for k, v in m[style].items()})
    tracker.summary({"train/last_epoch_loss": fit["last_epoch_loss"], "n_train_pairs": len(examples)})

    # stage=STAGE so write_manifest() lands in models/embedding/<sid>/ next to the model
    m = Manifest(snapshot_id=snapshot_id, stage=STAGE, params={**cfg, "model_version": MODEL_VERSION})
    m.add_parent("rag", snapshot_id)
    m.add_file(out_dir / "metrics.json")
    for f in sorted(model_dir.rglob("*")):
        if f.is_file():
            m.add_file(f)
    m.metrics = {"n_train_pairs": len(examples), "n_eval_papers": len(held), "before": before, "after": after}
    write_manifest(m)
    set_latest(STAGE, snapshot_id)
    remote.push(f"{STAGE}/{snapshot_id}", f"{STAGE}/LATEST")
    # the W&B model artifact is one zip of the model folder (config, tokenizer, weights); made after the push so
    # the bucket holds the folder only
    zip_path = Path(shutil.make_archive(str(out_dir / MODEL_DIR), "zip", root_dir=model_dir))
    tracker.artifact(zip_path, name="minilm-ft", type="model",
                     metadata={"snapshot_id": snapshot_id, "model_version": MODEL_VERSION, "after": after})
    url = tracker.url                     # read before finish(), which drops the run
    tracker.finish()
    log.info("done: %s (%s)", out_dir, "W&B " + url if url else "W&B off")


if __name__ == "__main__":
    main()
