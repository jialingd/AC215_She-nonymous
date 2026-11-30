"""Evaluate the Hacker News AI/ML filter (keyword / domain / arXiv category / semantic) against human labels.

Step 1 - sample: pull ALL stories >= min_points for a few days (kept AND rejected by the filter), score
them with the same rules as ingestion, and write a CSV to label by hand:

    cd src/data-collector
    uv run python ../../scripts/eval_hn_filter.py sample --days 3 --out ../../docs/hn_filter_sample.csv

Step 2 - label: fill the `label` column with 1 (AI/ML) or 0 (not AI/ML), e.g. in a spreadsheet.

Step 3 - score: precision / recall of the filter, per rule, and the best semantic threshold:

    uv run python ../../scripts/eval_hn_filter.py score ../../docs/hn_filter_sample.csv

Paste the printed table into docs/experiments.md and set `semantic_threshold` in configs/pipeline.yaml.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

# Import the collector's own code, so the rules being evaluated are exactly the ones ingestion runs.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "data-collector"))


def sample(args) -> None:
    from rp_common import load_config

    from ingestion.sources import hackernews as hn

    cfg = load_config()["ingestion"]["hackernews"]
    # The sample must contain stories the filter would reject too, otherwise recall cannot be measured.
    # Note: semantic_threshold_research is not lowered, so low-scoring stories on general research sites are
    # still dropped before sampling.
    cfg = {**cfg, "semantic_threshold": -1.0}  # score everything; decide the threshold later
    pattern = hn.compile_terms(cfg.get("ai_terms") or hn.DEFAULT_AI_TERMS)
    scorer = hn.SemanticScorer(cfg.get("semantic_anchors") or hn.DEFAULT_ANCHORS,
                               cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
    rows = []
    # Same lag as ingestion: sample days just older than window_end_days_ago (stories of a day are final by then).
    day0 = datetime.now(timezone.utc).date() - timedelta(days=cfg.get("window_end_days_ago", 30) + args.days)
    for i in range(args.days):
        d = day0 + timedelta(days=i)
        start = int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())
        hits = hn._fetch_range(start, start + 86400, int(cfg.get("min_points", 10)))
        for h in hn._classify(hits, cfg, scorer, pattern):  # threshold -1 keeps every story
            rule = h["_ai_check"]
            if rule == "semantic":  # would it pass with the real threshold?
                rule = "semantic" if (h.get("_score") or 0) >= args.threshold else "rejected"
            rows.append({"day": d.isoformat(), "title": h.get("title"), "url": h.get("url") or "",
                         "points": h.get("points"), "rule": rule, "ai_score": h.get("_score"), "label": ""})
    # Fixed seed: the labelled sample can be regenerated identically.
    random.Random(42).shuffle(rows)
    rows = rows[: args.n]
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} stories to {args.out} - fill the 'label' column with 1 / 0")


def score(args) -> None:
    rows = [r for r in csv.DictReader(open(args.csv)) if r["label"].strip() in ("0", "1")]
    y = [int(r["label"]) for r in rows]

    def pr(pred):
        tp = sum(p and t for p, t in zip(pred, y))
        fp = sum(p and not t for p, t in zip(pred, y))
        fn = sum((not p) and t for p, t in zip(pred, y))
        prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
        return prec, rec, 2 * prec * rec / max(prec + rec, 1e-9)

    print(f"{len(rows)} labelled stories, {sum(y)} AI/ML ({sum(y) / max(len(y), 1):.0%})\n")
    print("| filter | precision | recall | F1 |\n|---|---|---|---|")
    # "unverified" counts as kept because ingestion keeps it (arXiv lookup failed; better than losing a paper story).
    no_sem = [r["rule"] in ("domain", "arxiv_category", "keyword", "unverified") for r in rows]
    print("| domain + arXiv + keyword | %.2f | %.2f | %.2f |" % pr(no_sem))
    best = None
    # Grid over the semantic threshold; F1 balances keeping off-topic stories against losing AI/ML ones.
    for th in [x / 100 for x in range(30, 66, 5)]:
        pred = [k or (r["rule"] in ("semantic", "rejected") and float(r["ai_score"] or 0) >= th)
                for k, r in zip(no_sem, rows)]
        p, rc, f1 = pr(pred)
        print(f"| + semantic >= {th:.2f} | {p:.2f} | {rc:.2f} | {f1:.2f} |")
        if best is None or f1 > best[1]:
            best = (th, f1)
    print(f"\nbest semantic_threshold by F1: {best[0]:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--days", type=int, default=3)
    s.add_argument("--n", type=int, default=200)
    s.add_argument("--threshold", type=float, default=0.45)
    s.add_argument("--out", default="hn_filter_sample.csv")
    c = sub.add_parser("score")
    c.add_argument("csv")
    args = ap.parse_args()
    sample(args) if args.cmd == "sample" else score(args)


if __name__ == "__main__":
    main()
