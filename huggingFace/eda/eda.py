#!/usr/bin/env python3
"""Exploratory data analysis of one Hugging Face snapshot.

Usage (from huggingFace/):
    python3 eda/eda.py                 # latest snapshot (data/raw/LATEST)
    python3 eda/eda.py <snapshot_id>

Writes eda/figures/<snapshot_id>/*.png and summary.json, and prints the key numbers.
Reads the raw snapshot (not the preview) because the richer fields -- ai_keywords,
tags, base_model relations, matched_queries -- only live there.
"""
from __future__ import annotations

import collections
import json
import re
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HF = Path(__file__).resolve().parents[1]
RAW = HF / "data" / "raw"
SID = sys.argv[1] if len(sys.argv) > 1 else (RAW / "LATEST").read_text().strip()
SNAP = RAW / SID
OUT = HF / "eda" / "figures" / SID
OUT.mkdir(parents=True, exist_ok=True)

# reference palette (dataviz skill), light mode
C = dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", grid="#e6e5e0",
         s1="#2a78d6", s2="#eb6834", s3="#1baf7a", gray="#a8a7a2")
plt.rcParams.update({
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"], "savefig.facecolor": C["surface"],
    "text.color": C["text"], "axes.labelcolor": C["text2"], "xtick.color": C["text2"], "ytick.color": C["text2"],
    "axes.edgecolor": C["grid"], "axes.grid": True, "grid.color": C["grid"], "grid.linewidth": 0.6,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.titlepad": 10, "savefig.dpi": 150, "savefig.bbox": "tight",
})
S: dict = {"snapshot_id": SID}


def load(name: str) -> pd.DataFrame:
    p = SNAP / f"{name}.jsonl"
    return pd.DataFrame([json.loads(l) for l in open(p) if l.strip()]) if p.exists() else pd.DataFrame()


def save(fig, name: str) -> None:
    fig.savefig(OUT / name)
    plt.close(fig)


def norm_kw(k: str) -> str:
    """Cheap surface-form normalization: lowercase, hyphens->spaces, plural -> singular on the last word."""
    k = re.sub(r"[-_/]+", " ", k.lower()).strip()
    k = re.sub(r"\s+", " ", k)
    w = k.split(" ")
    if " of " not in k and len(w[-1]) > 3 and w[-1].endswith("s") and not w[-1].endswith("ss"):
        w[-1] = w[-1][:-1]
    return " ".join(w)


# ----------------------------------------------------------------------------- load
papers = load("daily_papers")
feed = papers[papers.search_query.isna()].copy()
feed["day"] = feed.submitted_at.str[:10]
art = pd.concat([load(k) for k in ("models", "datasets", "spaces")], ignore_index=True)
art["trending"] = art.matched_queries.apply(lambda q: "trending" in q)
new = art[~art.trending].copy()
created = pd.to_datetime(new.created_at, utc=True)
window_days = (created.max() - created.min()).total_seconds() / 86400
feed_days = feed.day.nunique()

S["counts"] = {"papers_total": len(papers), "papers_feed": len(feed), "papers_search_only": len(papers) - len(feed),
               "feed_days": feed_days, **{f"{k}s_new": int((new.kind == k).sum()) for k in ("model", "dataset", "space")},
               "trending_items": int(art.trending.sum()), "artifact_window_days": round(window_days, 2)}

# ----------------------------------------------------------------------------- 1. papers per day + upvote age bias
d = feed.groupby("day").agg(papers=("id", "size"), med_up=("upvotes", "median"))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.2), sharex=True, gridspec_kw={"hspace": 0.45})
x = np.arange(len(d))
a1.bar(x, d.papers, color=C["s1"], width=0.55)
a1.set_title("Papers posted to the Daily Papers feed, per weekday")
a1.set_ylabel("papers")
a2.plot(x, d.med_up, color=C["s2"], lw=2, marker="o", ms=6)
a2.set_title("Median upvotes by posting day: recent papers haven't collected votes yet")
a2.set_ylabel("median upvotes")
a2.set_ylim(0, None)
a2.set_xticks(x)
a2.set_xticklabels([s[5:] for s in d.index])
for a in (a1, a2):
    a.grid(axis="x", visible=False)
for i in (0, len(d) - 1):
    a2.annotate(f"{d.med_up.iloc[i]:g}", (x[i], d.med_up.iloc[i]), textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=9, color=C["text2"])
save(fig, "01_papers_per_day.png")
S["papers_per_day"] = d.papers.to_dict()
S["median_upvotes_per_day"] = d.med_up.to_dict()

# ----------------------------------------------------------------------------- 2. keyword long tail
kw = feed[["id", "day", "ai_keywords"]].explode("ai_keywords").dropna(subset=["ai_keywords"])
kw["raw"] = kw.ai_keywords.str.lower().str.strip()
kw["norm"] = kw.ai_keywords.map(norm_kw)
vc_raw, vc = kw.raw.value_counts(), kw.norm.value_counts()
S["keywords"] = {"mentions": len(kw), "per_paper": round(len(kw) / len(feed), 1),
                 "distinct_raw": int(vc_raw.size), "distinct_normalized": int(vc.size),
                 "singleton_share_raw": round(float((vc_raw == 1).mean()), 3),
                 "singleton_share_normalized": round(float((vc == 1).mean()), 3),
                 "in_10plus_papers": int((vc >= 10).sum()), "in_5plus_papers": int((vc >= 5).sum())}
fig, ax = plt.subplots(figsize=(8, 4))
ax.loglog(np.arange(1, len(vc) + 1), vc.values, color=C["s1"], lw=2)
ax.set_title(f"{vc.size:,} distinct keywords across {len(feed)} papers; "
             f"{(vc == 1).mean():.0%} appear in only one paper")
ax.set_xlabel("keyword rank (log)")
ax.set_ylabel("papers mentioning it (log)")
ax.annotate(vc.index[0], (1, vc.iloc[0]), textcoords="offset points", xytext=(8, -4), fontsize=9, color=C["text2"])
save(fig, "02_keyword_long_tail.png")

# ----------------------------------------------------------------------------- 3. top keywords
top = vc.head(20)[::-1]
fig, ax = plt.subplots(figsize=(8, 5.5))
ax.barh(top.index, top.values, color=C["s1"], height=0.6)
ax.set_title(f"Most frequent paper keywords, {d.index[0][5:]} to {d.index[-1][5:]} (after light normalization)")
ax.set_xlabel("papers")
ax.grid(axis="y", visible=False)
for y, v in enumerate(top.values):
    ax.text(v + 0.5, y, str(v), va="center", fontsize=8, color=C["text2"])
save(fig, "03_top_keywords.png")
S["top_keywords"] = vc.head(30).to_dict()

# ----------------------------------------------------------------------------- 4. uploader concentration
fig, ax = plt.subplots(figsize=(8, 4))
conc = {}
for kind, color in (("model", C["s1"]), ("dataset", C["s2"]), ("space", C["s3"])):
    a = new[new.kind == kind].author.value_counts()
    cum = a.cumsum().values / a.sum()
    n = min(50, len(cum))
    ax.plot(np.arange(1, n + 1), cum[:n] * 100, color=color, lw=2, label=f"{kind}s")
    ax.annotate(f"{kind}s", (n, cum[n - 1] * 100), textcoords="offset points", xytext=(6, -3), fontsize=9, color=C["text2"])
    conc[kind] = {"items": int(a.sum()), "authors": int(a.size), "top1_share": round(float(cum[0]), 3),
                  "top10_share": round(float(cum[min(9, len(cum) - 1)]), 3), "top_authors": a.head(5).to_dict()}
ax.set_title("Share of new artifacts uploaded by the most active accounts")
ax.set_xlabel("top N uploaders")
ax.set_ylabel("cumulative share of items (%)")
ax.set_ylim(0, 100)
ax.legend(frameon=False, loc="lower right")
save(fig, "04_uploader_concentration.png")
S["uploader_concentration"] = conc

# ----------------------------------------------------------------------------- 5. what new models are
models = new[new.kind == "model"]


def relation(tags: list[str]) -> str:
    rels = [t.split(":")[1] for t in tags if t.startswith("base_model:") and t.count(":") >= 2]
    return rels[0] if rels else "no base model declared"


rel = models.tags.map(relation).value_counts()
fig, ax = plt.subplots(figsize=(8, 3.2))
r = rel[::-1]
ax.barh(r.index, r.values, color=C["s1"], height=0.55)
ax.set_title(f"New models by declared relation to a base model (n={len(models):,})")
ax.set_xlabel("models")
ax.grid(axis="y", visible=False)
for y, v in enumerate(r.values):
    ax.text(v + 8, y, f"{v} ({v / len(models):.0%})", va="center", fontsize=8, color=C["text2"])
save(fig, "05_model_derivatives.png")
bases = collections.Counter(t.split(":", 2)[2] for ts in models.tags for t in ts
                            if t.startswith("base_model:") and t.count(":") >= 2)
S["model_relations"] = rel.to_dict()
S["top_base_models"] = dict(bases.most_common(10))

# ----------------------------------------------------------------------------- 6. papers vs artifacts per term
TERMS = {
    "VLA / robot policies": r"vision-language-action|\bvla\b|openpi|smolvla|libero",
    "distillation": r"distill",
    "MoE": r"mixture[- ]of[- ]experts|\bmoe\b|-a\d+b\b",
    "GRPO": r"\bgrpo\b",
    "world models": r"world[- ]?(?:action )?models?",
    "flow matching": r"flow[- ]matching",
    "spatial reasoning": r"spatial[- ]reason",
    "sparse attention": r"sparse[- ]attention",
}
rows = []
ptext = (feed.title + " " + feed.summary.fillna("") + " " + feed.ai_keywords.map(" ".join)).str.lower()
atext = (new.id.fillna("") + " " + new.card_text.fillna("") + " " + new.tags.map(" ".join)).str.lower()
for name, rx in TERMS.items():
    rows.append((name, ptext.str.contains(rx, regex=True).sum() / feed_days,
                 atext.str.contains(rx, regex=True).sum() / window_days))
t = pd.DataFrame(rows, columns=["term", "papers_per_day", "artifacts_per_day"]).sort_values("artifacts_per_day")
fig, ax = plt.subplots(figsize=(8, 4.2))
y = np.arange(len(t))
ax.hlines(y, t[["papers_per_day", "artifacts_per_day"]].min(axis=1), t[["papers_per_day", "artifacts_per_day"]].max(axis=1),
          color=C["gray"], lw=1.5)
ax.scatter(t.papers_per_day, y, color=C["s1"], s=55, zorder=3, label="papers / feed day", edgecolor=C["surface"], linewidth=2)
ax.scatter(t.artifacts_per_day, y, color=C["s2"], s=55, zorder=3, label="new artifacts / day", edgecolor=C["surface"], linewidth=2)
ax.set_xscale("log")
ax.set_yticks(y)
ax.set_yticklabels(t.term)
ax.grid(axis="y", visible=False)
ax.set_xlabel("items per day (log)")
ax.set_title("Same topic, two signals: research output vs. things people are building")
ax.legend(frameon=False, loc="lower right")
save(fig, "06_papers_vs_artifacts.png")
S["term_rates"] = t.round(2).set_index("term").to_dict(orient="index")

# ----------------------------------------------------------------------------- engagement, linkage, noise
S["engagement"] = {
    "papers_share_upvoted": round(float((feed.upvotes > 0).mean()), 3),
    "papers_upvotes_median": float(feed.upvotes.median()),
    "papers_upvotes_p90": float(feed.upvotes.quantile(0.9)),
    "papers_corr_upvotes_comments": round(float(feed.upvotes.corr(feed.num_comments)), 2),
    "papers_corr_upvotes_github_stars": round(float(feed.upvotes.corr(feed.github_stars)), 2),
    **{f"{k}s_share_liked": round(float((new[new.kind == k].likes > 0).mean()), 3) for k in ("model", "dataset", "space")},
}
feed_ids = set(feed.arxiv_id)
art_arxiv = new.tags.map(lambda ts: {t[6:] for t in ts if t.startswith("arxiv:")})
S["linkage"] = {
    "papers_with_github": round(float(feed.github_repo.notna().mean()), 3),
    "artifacts_with_arxiv_tag": int((art_arxiv.map(len) > 0).sum()),
    "artifacts_linked_to_feed_paper": int(art_arxiv.map(lambda s: bool(s & feed_ids)).sum()),
}
S["noise"] = {
    "models_with_template_arxiv_1910.09700": int(new.tags.map(lambda ts: "arxiv:1910.09700" in ts).sum()),
    "agent_course_spaces": int(new.tags.map(lambda ts: "agent-course" in ts).sum()),
    "search_only_papers_published_before_window": int((papers.search_query.notna() &
                                                       (papers.published_at < feed.submitted_at.min())).sum()),
}

(OUT / "summary.json").write_text(json.dumps(S, indent=2, default=str))
print(json.dumps(S, indent=2, default=str))
print(f"\nfigures -> {OUT}")
