"""Generate a small, clearly SYNTHETIC sample of Reddit + X posts.

Purpose: lets anyone run the full pipeline offline (no API keys) and gives the
trend stage a known ground truth to sanity-check against:
  * growing topics : test-time compute / reasoning, diffusion language models,
                     on-device small VLMs
  * flat topics    : mixture of experts, RL for robotics, PhD/career questions,
                     vision transformers
  * fading topic   : state space models (Mamba)

Every record has "synthetic": true. Real data comes from the ingestion container
when REDDIT_* credentials are set in .env.

Usage:  python scripts/make_sample_data.py --end 2026-10-12 --days 35
"""

from __future__ import annotations

import argparse
import json
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path

TOPICS = {
    "test_time_compute": {
        "trend": "grow",
        "base": 2.0,
        "subs": ["MachineLearning", "LocalLLaMA"],
        "phrases": [
            "test-time compute scaling", "longer reasoning traces", "inference-time search",
            "verifier-guided decoding", "thinking tokens budget", "process reward models",
            "self-consistency with more samples", "reasoning RL on math",
        ],
        "papers": ["2510.01234", "2509.11877", "2510.04410"],
    },
    "diffusion_lm": {
        "trend": "grow",
        "base": 1.0,
        "subs": ["MachineLearning", "LanguageTechnology"],
        "phrases": [
            "diffusion language models", "masked diffusion for text", "parallel token denoising",
            "discrete diffusion LLM", "non-autoregressive generation", "diffusion LM sampling steps",
        ],
        "papers": ["2510.02211", "2509.20007"],
    },
    "ondevice_vlm": {
        "trend": "grow",
        "base": 1.0,
        "subs": ["LocalLLaMA", "computervision"],
        "phrases": [
            "small vision-language model on a phone", "on-device VLM", "quantized multimodal model",
            "edge VLM latency", "tiny VLM for OCR", "4-bit vision encoder",
        ],
        "papers": ["2510.03321"],
    },
    "moe": {
        "trend": "flat",
        "base": 3.0,
        "subs": ["MachineLearning", "LocalLLaMA", "deeplearning"],
        "phrases": [
            "mixture of experts routing", "expert load balancing", "sparse MoE inference",
            "MoE expert parallelism", "router collapse in MoE",
        ],
        "papers": ["2401.04088"],
    },
    "rl_robotics": {
        "trend": "flat",
        "base": 2.5,
        "subs": ["reinforcementlearning", "MachineLearning"],
        "phrases": [
            "sim-to-real transfer", "PPO for robot manipulation", "reward shaping for locomotion",
            "offline RL on robot data", "policy learning from demonstrations",
        ],
        "papers": ["2310.08864"],
    },
    "career": {
        "trend": "flat",
        "base": 3.0,
        "subs": ["learnmachinelearning", "MachineLearning"],
        "phrases": [
            "PhD application advice", "how to read ML papers", "first ML research project",
            "industry vs academia", "learning PyTorch from scratch",
        ],
        "papers": [],
    },
    "vit": {
        "trend": "flat",
        "base": 2.0,
        "subs": ["computervision", "deeplearning"],
        "phrases": [
            "vision transformer fine-tuning", "ViT patch size", "DINO features for segmentation",
            "self-supervised ViT pretraining", "ViT vs CNN on small datasets",
        ],
        "papers": ["2304.07193"],
    },
    "ssm": {
        "trend": "fade",
        "base": 3.0,
        "subs": ["MachineLearning", "deeplearning"],
        "phrases": [
            "state space models", "Mamba selective scan", "linear-time sequence models",
            "SSM vs attention on long context", "hybrid Mamba transformer",
        ],
        "papers": ["2312.00752"],
    },
}

REDDIT_TEMPLATES = [
    ("[D] Thoughts on {p}?", "I've been reading about {p} and {q}. Is anyone seeing real gains in practice? {link}"),
    ("[R] New paper on {p}", "Paper: {link}. They combine {p} with {q} and report strong results. Curious what this sub thinks."),
    ("Anyone tried {p}?", "Trying {p} for my project. Compared to {q}, it seems more promising but harder to tune. {link}"),
    ("[P] Open-source repo for {p}", "Released a small repo implementing {p} ({q} included). Feedback welcome! https://github.com/example/{slug}"),
    ("Question about {p}", "Beginner question: how does {p} relate to {q}? Any good resources?"),
]
X_TEMPLATES = [
    "New paper: {p} meets {q}. Surprisingly strong results. {link}",
    "Hot take: {p} is going to matter more than {q} this year.",
    "Thread on {p}: what works, what doesn't, and why {q} matters. {link}",
    "We just released code for {p} with {q}. https://github.com/example/{slug}",
    "Reading group this week: {p}. Lots of questions about {q}. {link}",
]


def rate(topic: dict, day_idx: int, n_days: int) -> float:
    t = day_idx / max(n_days - 1, 1)
    if topic["trend"] == "grow":
        return topic["base"] * (0.4 + 3.6 * t**2)  # slow start, accelerating
    if topic["trend"] == "fade":
        return topic["base"] * (1.4 - 1.1 * t)
    return topic["base"]


def make(end: datetime, days: int, seed: int) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    reddit, x = [], []
    n_authors = 400
    for d in range(days):
        day = end - timedelta(days=days - 1 - d)
        for name, topic in TOPICS.items():
            lam = rate(topic, d, days)
            for platform, out in (("reddit", reddit), ("x", x)):
                k = max(0, int(rng.gauss(lam, lam**0.5 * 0.6) + 0.5))
                if platform == "x":
                    k = max(0, int(k * 0.6 + 0.5))
                for _ in range(k):
                    p, q = rng.sample(topic["phrases"], 2)
                    paper = rng.choice(topic["papers"]) if topic["papers"] and rng.random() < 0.6 else None
                    link = f"https://arxiv.org/abs/{paper}" if paper else ""
                    ts = day.replace(hour=rng.randint(0, 23), minute=rng.randint(0, 59), second=rng.randint(0, 59))
                    slug = p.replace(" ", "-")[:30]
                    author = f"user{rng.randint(0, n_authors)}"
                    # growing topics attract more distinct authors over time
                    if topic["trend"] == "grow":
                        author = f"user{rng.randint(0, int(60 + 340 * d / days))}"
                    if platform == "reddit":
                        title, body = rng.choice(REDDIT_TEMPLATES)
                        out.append({
                            "id": f"t3_s{len(out):05d}",
                            "kind": "post",
                            "subreddit": rng.choice(topic["subs"]),
                            "title": title.format(p=p, q=q),
                            "selftext": body.format(p=p, q=q, link=link, slug=slug),
                            "author": author,
                            "created_utc": ts.timestamp(),
                            "score": max(0, int(rng.expovariate(1 / 25))),
                            "num_comments": max(0, int(rng.expovariate(1 / 8))),
                            "url": link or f"https://www.reddit.com/r/{rng.choice(topic['subs'])}/",
                            "synthetic": True,
                            "_true_topic": name,
                        })
                    else:
                        out.append({
                            "id": f"x{len(out):06d}",
                            "text": rng.choice(X_TEMPLATES).format(p=p, q=q, link=link, slug=slug),
                            "author_id": author,
                            "created_at": ts.isoformat().replace("+00:00", "Z"),
                            "public_metrics": {
                                "like_count": max(0, int(rng.expovariate(1 / 40))),
                                "retweet_count": max(0, int(rng.expovariate(1 / 6))),
                                "reply_count": max(0, int(rng.expovariate(1 / 4))),
                            },
                            "lang": "en",
                            "synthetic": True,
                            "_true_topic": name,
                        })
    # a few junk rows so preprocessing has something to clean
    reddit.append(dict(reddit[0], id="t3_dup00001"))                      # exact duplicate
    reddit.append(dict(reddit[1], id="t3_short0001", title="lol", selftext=""))  # too short
    reddit.append(dict(reddit[2], id="t3_nonen0001", title="Pregunta sobre modelos",
                       selftext="¿Alguien sabe cómo entrenar un modelo de difusión para generar texto en español?"))
    return reddit, x


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end", default="2026-10-12")
    ap.add_argument("--days", type=int, default=35)
    ap.add_argument("--seed", type=int, default=215)
    ap.add_argument("--out", default="data/sample")
    a = ap.parse_args()
    end = datetime.fromisoformat(a.end).replace(tzinfo=timezone.utc)
    reddit, x = make(end, a.days, a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("reddit_sample.jsonl", reddit), ("x_sample.jsonl", x)):
        with open(out / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(rows)} rows -> {out / name}")


if __name__ == "__main__":
    main()
