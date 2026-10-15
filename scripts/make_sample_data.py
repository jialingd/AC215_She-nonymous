"""Generate a small, clearly SYNTHETIC sample for every data source + a sample paper knowledge base.

Purpose: lets anyone run the full pipeline offline (no API keys) and gives the trend stage a
known ground truth to sanity-check against:
  * growing topics : test-time compute / reasoning, diffusion language models, on-device small VLMs
  * flat topics    : mixture of experts, RL for robotics, ML careers/learning, vision transformers
  * fading topic   : state space models (Mamba)

Files (all records have "synthetic": true and a "_true_topic" label):
  data/sample/hackernews_sample.jsonl     HN stories + comments        (ingestion contract: hackernews)
  data/sample/arxiv_sample.jsonl          arXiv papers                 (contract: arxiv)
  data/sample/kaggle_sample.jsonl         Meta Kaggle items            (contract: kaggle)
  data/sample/huggingface_sample.jsonl    HF models / datasets / papers (contract: huggingface)
  data/sample/google_trends_sample.jsonl  keyword x day interest       (contract: google_trends)
  data/sample/kb/conference_papers_sample.jsonl  NeurIPS / ICML / ICLR papers for the RAG knowledge base

Usage:  python scripts/make_sample_data.py --end 2026-10-12 --days 49
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

TOPICS = {
    "test_time_compute": {
        "trend": "grow", "base": 2.0, "cats": ["cs.LG", "cs.CL"], "hf": ["text-generation", "reasoning"],
        "keyword": "test-time compute",
        "phrases": ["test-time compute scaling", "longer reasoning traces", "inference-time search",
                    "verifier-guided decoding", "thinking tokens budget", "process reward models",
                    "self-consistency with more samples", "reasoning RL on math"],
    },
    "diffusion_lm": {
        "trend": "grow", "base": 1.0, "cats": ["cs.CL", "cs.LG"], "hf": ["text-generation", "diffusion"],
        "keyword": "diffusion language model",
        "phrases": ["diffusion language models", "masked diffusion for text", "parallel token denoising",
                    "discrete diffusion LLM", "non-autoregressive generation", "diffusion LM sampling steps"],
    },
    "ondevice_vlm": {
        "trend": "grow", "base": 1.0, "cats": ["cs.CV", "cs.LG"], "hf": ["image-text-to-text", "gguf"],
        "keyword": "on-device vlm",
        "phrases": ["small vision-language model on a phone", "on-device VLM", "quantized multimodal model",
                    "edge VLM latency", "tiny VLM for OCR", "4-bit vision encoder"],
    },
    "moe": {
        "trend": "flat", "base": 3.0, "cats": ["cs.LG", "cs.DC"], "hf": ["text-generation", "moe"],
        "keyword": "mixture of experts",
        "phrases": ["mixture of experts routing", "expert load balancing", "sparse MoE inference",
                    "MoE expert parallelism", "router collapse in MoE"],
    },
    "rl_robotics": {
        "trend": "flat", "base": 2.5, "cats": ["cs.RO", "cs.LG"], "hf": ["robotics", "reinforcement-learning"],
        "keyword": "robot learning",
        "phrases": ["sim-to-real transfer", "PPO for robot manipulation", "reward shaping for locomotion",
                    "offline RL on robot data", "policy learning from demonstrations"],
    },
    "career": {
        "trend": "flat", "base": 3.0, "cats": ["cs.CY"], "hf": ["tutorial"],
        "keyword": "machine learning course",
        "phrases": ["PhD application advice", "how to read ML papers", "first ML research project",
                    "industry vs academia", "learning PyTorch from scratch"],
    },
    "vit": {
        "trend": "flat", "base": 2.0, "cats": ["cs.CV"], "hf": ["image-classification", "image-segmentation"],
        "keyword": "vision transformer",
        "phrases": ["vision transformer fine-tuning", "ViT patch size", "DINO features for segmentation",
                    "self-supervised ViT pretraining", "ViT vs CNN on small datasets"],
    },
    "ssm": {
        "trend": "fade", "base": 3.0, "cats": ["cs.LG", "cs.CL"], "hf": ["text-generation", "mamba"],
        "keyword": "mamba model",
        "phrases": ["state space models", "Mamba selective scan", "linear-time sequence models",
                    "SSM vs attention on long context", "hybrid Mamba transformer"],
    },
}
# relative volume of each source compared with a topic's base rate
SOURCE_SCALE = {"hackernews": 1.0, "arxiv": 0.8, "kaggle": 0.35, "huggingface": 0.6}

HN_STORIES = [
    "Show HN: open-source implementation of {p}",
    "{P} - what works and what doesn't",
    "Ask HN: is anyone using {p} in production?",
    "New paper: {p} meets {q}",
]
HN_COMMENTS = [
    "We tried {p} last month. Compared to {q} it was more promising but harder to tune.",
    "The interesting part is how {p} interacts with {q}. Has anyone measured this?",
    "Honestly {p} feels overhyped until someone shows gains on {q}.",
]
ARXIV_TITLES = ["{P}: scaling laws and limits", "Rethinking {p} with {q}", "Efficient {p} via {q}",
                "On the role of {q} in {p}", "A simple baseline for {p}"]
ARXIV_ABSTRACT = ("We study {p} and its relation to {q}. Prior work treats them separately; we propose a "
                  "unified method and evaluate it on standard benchmarks. Our experiments show consistent "
                  "gains over strong baselines, and an ablation isolates the effect of {q}. Code is released.")
KAGGLE = {
    "dataset": ("{P} benchmark dataset", "A curated dataset for experiments on {p} and {q}."),
    "competition": ("{P} challenge", "Build the best model for {p}; evaluation also covers {q}."),
    "kernel": ("{P} starter notebook", "Baseline notebook exploring {p} with a comparison to {q}."),
    "forum_topic": ("Question about {p}", "How does {p} relate to {q}? Any good resources?"),
}
HF = {
    "model": ("{slug}-small", "A compact model for {p}, trained with {q}."),
    "dataset": ("{slug}-data", "Training and evaluation data for {p} ({q} subset included)."),
    "paper": ("{P}", "Daily paper: we revisit {p} and show that {q} matters more than expected."),
}
VENUES = [("NeurIPS", 2023), ("ICML", 2024), ("ICLR", 2024), ("NeurIPS", 2024), ("ICML", 2025), ("ICLR", 2025)]


def rate(topic: dict, day_idx: int, n_days: int) -> float:
    t = day_idx / max(n_days - 1, 1)
    if topic["trend"] == "grow":
        return topic["base"] * (0.4 + 3.6 * t**2)  # slow start, accelerating
    if topic["trend"] == "fade":
        return topic["base"] * (1.4 - 1.1 * t)
    return topic["base"]


def _fmt(s: str, p: str, q: str) -> str:
    return s.format(p=p, q=q, P=p[:1].upper() + p[1:], slug=p.lower().replace(" ", "-")[:30])


def make(end: datetime, days: int, seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    out = {k: [] for k in ("hackernews", "arxiv", "kaggle", "huggingface", "google_trends")}
    n_authors = 400
    for d in range(days):
        day = end - timedelta(days=days - 1 - d)
        for name, topic in TOPICS.items():
            lam = rate(topic, d, days)
            for src, scale in SOURCE_SCALE.items():
                mu = lam * scale
                k = max(0, int(rng.gauss(mu, max(mu, 0.1) ** 0.5 * 0.6) + 0.5))
                for _ in range(k):
                    p, q = rng.sample(topic["phrases"], 2)
                    ts = day.replace(hour=rng.randint(0, 23), minute=rng.randint(0, 59), second=rng.randint(0, 59))
                    hi = int(60 + 340 * d / days) if topic["trend"] == "grow" else n_authors
                    author = f"user{rng.randint(0, hi)}"   # growing topics attract new authors over time
                    rows = out[src]
                    base = {"synthetic": True, "_true_topic": name}
                    if src == "hackernews":
                        is_comment = rng.random() < 0.5
                        rid = f"s{len(rows):06d}"
                        rows.append({
                            "id": rid, "kind": "comment" if is_comment else "post",
                            "title": "" if is_comment else _fmt(rng.choice(HN_STORIES), p, q),
                            "text": _fmt(rng.choice(HN_COMMENTS), p, q) if is_comment else "",
                            "author": author, "created_utc": int(ts.timestamp()),
                            "points": 0 if is_comment else max(0, int(rng.expovariate(1 / 30))),
                            "num_comments": 0 if is_comment else max(0, int(rng.expovariate(1 / 10))),
                            "url": "" if is_comment else f"https://example.com/{rid}",
                            "permalink": f"https://news.ycombinator.com/item?id={rid}",
                            "story_id": None, "query": topic["keyword"], **base,
                        })
                    elif src == "arxiv":
                        aid = f"26{(d % 12) + 1:02d}.{len(rows):05d}"
                        rows.append({
                            "id": aid, "title": _fmt(rng.choice(ARXIV_TITLES), p, q),
                            "abstract": _fmt(ARXIV_ABSTRACT, p, q),
                            "authors": [author, f"user{rng.randint(0, n_authors)}"],
                            "categories": topic["cats"], "primary_category": topic["cats"][0],
                            "published": ts.isoformat().replace("+00:00", "Z"),
                            "updated": ts.isoformat().replace("+00:00", "Z"),
                            "url": f"https://arxiv.org/abs/{aid}", "pdf_url": f"https://arxiv.org/pdf/{aid}", **base,
                        })
                    elif src == "kaggle":
                        kind = rng.choice(list(KAGGLE))
                        title, text = KAGGLE[kind]
                        rows.append({
                            "id": f"{kind}:{len(rows):06d}", "kind": kind, "title": _fmt(title, p, q),
                            "text": _fmt(text, p, q), "author": author,
                            "created_at": ts.isoformat().replace("+00:00", "Z"),
                            "votes": max(0, int(rng.expovariate(1 / 15))), "comments": max(0, int(rng.expovariate(1 / 5))),
                            "tags": [topic["keyword"]], "url": f"https://www.kaggle.com/s/{len(rows)}", **base,
                        })
                    else:
                        kind = rng.choice(list(HF))
                        title, text = HF[kind]
                        rows.append({
                            "id": f"{kind}:{author}/{_fmt('{slug}', p, q)}-{len(rows)}", "kind": kind,
                            "title": _fmt(title, p, q), "text": _fmt(text, p, q), "author": author,
                            "created_at": ts.isoformat().replace("+00:00", "Z"),
                            "likes": max(0, int(rng.expovariate(1 / 20))),
                            "downloads": 0 if kind == "paper" else max(0, int(rng.expovariate(1 / 500))),
                            "tags": topic["hf"], "url": f"https://huggingface.co/s/{len(rows)}", **base,
                        })
            # Google Trends: one interest value per keyword per day (0-100, noisy, follows the trend)
            interest = min(100, max(0, int(round(18 * lam + rng.gauss(0, 4)))))
            out["google_trends"].append({
                "id": f"{topic['keyword']}|{day.date()}", "keyword": topic["keyword"], "date": str(day.date()),
                "interest": interest, "geo": "", "timeframe": f"{days}d", "synthetic": True, "_true_topic": name,
            })
    hn = out["hackernews"]
    # a few junk rows so preprocessing has something to clean
    hn.append(dict(hn[0], id="dup00001"))                                         # exact duplicate text
    hn.append(dict(hn[1], id="short0001", kind="comment", title="", text="lol"))   # too short
    hn.append(dict(hn[2], id="nonen0001", kind="comment", title="",
                   text="¿Alguien sabe cómo entrenar un modelo de difusión para generar texto en español?"))
    return out


def make_kb(seed: int) -> list[dict]:
    """~6 synthetic conference papers per topic for the RAG knowledge base sample."""
    rng = random.Random(seed + 1)
    papers = []
    for name, topic in TOPICS.items():
        for i, (venue, year) in enumerate(VENUES):
            p, q = rng.sample(topic["phrases"], 2)
            papers.append({
                "paper_id": f"{venue.lower()}{year}-{name}-{i}",
                "title": _fmt(rng.choice(ARXIV_TITLES), p, q),
                "abstract": _fmt(ARXIV_ABSTRACT, p, q),
                "authors": [f"Author {rng.randint(1, 300)}", f"Author {rng.randint(1, 300)}"],
                "venue": venue, "year": year,
                "url": f"https://example.org/{venue.lower()}/{year}/{name}-{i}",
                "synthetic": True, "_true_topic": name,
            })
    return papers


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default="2026-10-12")
    ap.add_argument("--days", type=int, default=49)
    ap.add_argument("--seed", type=int, default=215)
    ap.add_argument("--out", default="data/sample")
    a = ap.parse_args()
    end = datetime.fromisoformat(a.end).replace(tzinfo=timezone.utc)
    out = Path(a.out)
    (out / "kb").mkdir(parents=True, exist_ok=True)
    files = {f"{k}_sample.jsonl": v for k, v in make(end, a.days, a.seed).items()}
    files["kb/conference_papers_sample.jsonl"] = make_kb(a.seed)
    for name, rows in files.items():
        with open(out / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {len(rows):5d} rows -> {out / name}")


if __name__ == "__main__":
    main()
