"""Offline evaluation of the /explain answers: are the explanations grounded in the retrieved papers?

Runs the real explain() of the api (same retrieval, prompt, Gemini call and citation checks as production) on
the top-N ranked topics of the current snapshot and reports three groups of numbers:

1. Format and citations (deterministic, from api/grounding.py; no extra LLM calls)
     parse_rate          share of answers that are valid JSON of the schema
     citation_valid_rate share of answers without citations to papers that were not retrieved
     claim_citation_rate share of claims (drivers) with at least one valid citation
     weak_claim_rate     share of claims whose words barely occur in their cited papers (lexical support)
     fallback_rate       share of requests that fell back to the template (LLM error)
     confidence mix, latency p50 / p95
2. Faithfulness (--judge): an LLM judge reads each claim and ONLY the papers it cites and answers
   supported / partial / unsupported  ->  faithfulness = supported share, (supported + partial) share
3. Retrieval relevance in production (--judge): the judge grades each retrieved paper 0-2 for the topic
   (label, keywords, representative posts)  ->  precision@k (grade >= 1) and nDCG@k. Unlike the known-item eval
   in rag/evaluate.py this needs no labels and measures the real /explain queries.

--compare runs everything twice, structured output (default) and the MS2 free-text prompt
(EXPLAIN_STRUCTURED=0), on the same topics: the A/B for "did structured output help?".

The judge is an LLM grading an LLM: use a different / stronger model when possible (JUDGE_MODEL), and check
it against people once: --export-annotations writes the claims with the judge's verdicts to a CSV, two team
members fill the `human` column, and --agreement <csv> reports judge-human agreement (Cohen's kappa).

Run (needs the pipeline data + GOOGLE_CLOUD_PROJECT or GEMINI_API_KEY, like the api):
    uv run python -m api.eval_explain --topics 20 --judge --compare
Output: data/eval/explain/<snapshot_id>.json, data/experiments/explain_eval.jsonl, W&B run when configured.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from contextlib import contextmanager

import numpy as np
from rp_common import get_logger
from rp_common.tracking import Tracker

import api.main as api

log = get_logger("explain_eval")

VERDICTS = ("supported", "partial", "unsupported")

CLAIM_JUDGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"reason": {"type": "STRING"},
                   "verdict": {"type": "STRING", "enum": list(VERDICTS)}},
    "required": ["reason", "verdict"], "propertyOrdering": ["reason", "verdict"],
}
RELEVANCE_JUDGE_SCHEMA = {
    "type": "OBJECT",
    "properties": {"grades": {"type": "ARRAY", "items": {"type": "OBJECT", "properties": {
        "id": {"type": "INTEGER"}, "grade": {"type": "INTEGER", "description": "0, 1 or 2"}},
        "required": ["id", "grade"]}}},
    "required": ["grades"],
}


# ----------------------------------------------------------------------------------------------- judges
def _judge_call(prompt: str, schema: dict) -> dict:
    backend = api.llm_backend()
    if backend is None:
        raise SystemExit("--judge needs GOOGLE_CLOUD_PROJECT or GEMINI_API_KEY")
    model = os.environ.get("JUDGE_MODEL") or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
    return json.loads(api.generate(prompt, model, backend, response_schema=schema))


def judge_claim(claim: str, cited: list[dict]) -> dict:
    papers = "\n".join(f"- {e.get('text', '')}" for e in cited) or "(no papers cited)"
    prompt = (
        "You check whether a claim is supported by the given paper abstracts. Use ONLY these abstracts, not "
        "your own knowledge.\n"
        "supported: the abstracts state or directly imply the claim.\n"
        "partial: part of the claim is supported, part goes beyond the abstracts.\n"
        "unsupported: the abstracts do not support the claim, or contradict it.\n\n"
        f"Claim: {claim}\n\nAbstracts:\n{papers}\n\nGive a one-sentence reason, then the verdict."
    )
    out = _judge_call(prompt, CLAIM_JUDGE_SCHEMA)
    return {"verdict": out.get("verdict") if out.get("verdict") in VERDICTS else "unsupported",
            "reason": out.get("reason", "")}


def judge_relevance(meta: dict, posts: list[str], evidence: list[dict]) -> list[int]:
    papers = "\n".join(f"[{i + 1}] {e.get('text', '')[:800]}" for i, e in enumerate(evidence))
    prompt = (
        "A research-trend dashboard shows a topic and papers retrieved to explain it. Grade each paper:\n"
        "2 = directly about this topic, 1 = related background, 0 = not relevant.\n\n"
        f"Topic: {meta.get('label')}\nKeywords: {', '.join(meta.get('keywords', []))}\n"
        "Example posts in the topic:\n" + "\n".join(f"- {p[:200]}" for p in posts[:3]) + "\n\n"
        f"Papers:\n{papers}"
    )
    grades = {g.get("id"): g.get("grade") for g in _judge_call(prompt, RELEVANCE_JUDGE_SCHEMA).get("grades", [])}
    return [int(min(2, max(0, grades.get(i + 1) or 0))) for i in range(len(evidence))]


def ndcg(grades: list[int], k: int) -> float:
    g = np.array(grades[:k], dtype=float)
    if not len(g) or g.max() == 0:
        return 0.0
    disc = 1 / np.log2(np.arange(2, len(g) + 2))
    ideal = np.sort(g)[::-1]
    return float(((2 ** g - 1) * disc).sum() / ((2 ** ideal - 1) * disc).sum())


# ----------------------------------------------------------------------------------------------- run
@contextmanager
def structured_mode(on: bool):
    old = os.environ.get("EXPLAIN_STRUCTURED")
    os.environ["EXPLAIN_STRUCTURED"] = "1" if on else "0"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("EXPLAIN_STRUCTURED", None)
        else:
            os.environ["EXPLAIN_STRUCTURED"] = old


def topic_posts(topic_id: int) -> list[str]:
    d = api.data()
    meta = d["topics"][topic_id]
    posts = d["posts"].set_index("post_id").reindex(meta.get("representative_post_ids", [])).dropna(subset=["text"])
    return posts["text"].astype(str).tolist()


def run_one(topic_id: int, judge: bool, k: int) -> dict:
    t0 = time.time()
    r = api.explain(topic_id, k=k)
    row = {"topic_id": topic_id, "latency_ms": round(1000 * (time.time() - t0)), "llm": r.get("llm"),
           "llm_error": r.get("llm_error"), "n_evidence": len(r.get("evidence", [])),
           "check": r.get("citation_check"), "structured": r.get("structured"), "explanation": r.get("explanation"),
           "evidence": [{k: e.get(k) for k in ("post_id", "title", "similarity", "text")} for e in r.get("evidence", [])]}
    if not judge or not r.get("llm"):
        return row
    ev = r["evidence"]
    claims = []
    if r.get("structured"):
        for d in r["structured"]["drivers"]:
            claims.append({"claim": d["claim"], "evidence_ids": d["evidence_ids"], "support": d["support"],
                           **judge_claim(d["claim"], [ev[i - 1] for i in d["evidence_ids"]])})
    else:  # free text: the whole explanation is one claim, judged against everything it cites
        ids = (r.get("citation_check") or {}).get("cited_ids", [])
        claims.append({"claim": r["explanation"], "evidence_ids": ids, "support": None,
                       **judge_claim(r["explanation"], [ev[i - 1] for i in ids])})
    row["claims"] = claims
    meta = api.data()["topics"][topic_id]
    row["relevance"] = judge_relevance(meta, topic_posts(topic_id), ev)
    return row


def aggregate(rows: list[dict], k: int) -> dict:
    llm = [r for r in rows if r["llm"]]
    checks = [r["check"] for r in llm if r.get("check")]
    claims_struct = [d for r in llm if r.get("structured") for d in r["structured"]["drivers"]]
    lat = [r["latency_ms"] for r in llm]
    m = {
        "n_topics": len(rows), "n_answered": len(llm),
        "fallback_rate": round(sum(1 for r in rows if r.get("llm_error")) / max(1, len(rows)), 4),
        "parse_rate": round(sum(1 for c in checks if c.get("structured")) / max(1, len(checks)), 4),
        "citation_valid_rate": round(sum(1 for c in checks if not c.get("invalid_ids")) / max(1, len(checks)), 4),
        "answers_ok_rate": round(sum(1 for c in checks if c.get("ok")) / max(1, len(checks)), 4),
        "claim_citation_rate": (round(sum(1 for d in claims_struct if d["evidence_ids"]) / len(claims_struct), 4)
                                if claims_struct else None),
        "weak_claim_rate": (round(sum(1 for d in claims_struct if not d["supported"]) / len(claims_struct), 4)
                            if claims_struct else None),
        "confidence_mix": {c: sum(1 for r in llm if (r.get("structured") or {}).get("confidence") == c)
                           for c in ("high", "medium", "low")},
        "latency_ms_p50": float(np.percentile(lat, 50)) if lat else None,
        "latency_ms_p95": float(np.percentile(lat, 95)) if lat else None,
    }
    judged = [c for r in llm for c in r.get("claims", [])]
    if judged:
        v = [c["verdict"] for c in judged]
        m["faithfulness_supported"] = round(v.count("supported") / len(v), 4)
        m["faithfulness_supported_or_partial"] = round((v.count("supported") + v.count("partial")) / len(v), 4)
        # does the cheap lexical score agree with the judge? (if yes, it is a usable online monitor)
        pairs = [(c["support"], c["verdict"] == "supported") for c in judged if c.get("support") is not None]
        if pairs and len({p[1] for p in pairs}) == 2:
            s_ok = [s for s, ok in pairs if ok]
            s_bad = [s for s, ok in pairs if not ok]
            m["lexical_support_mean_supported"] = round(float(np.mean(s_ok)), 3)
            m["lexical_support_mean_not_supported"] = round(float(np.mean(s_bad)), 3)
    rel = [r["relevance"] for r in llm if r.get("relevance")]
    if rel:
        m[f"retrieval_precision@{k}"] = round(float(np.mean([np.mean(np.array(g) >= 1) for g in rel])), 4)
        m[f"retrieval_ndcg@{k}"] = round(float(np.mean([ndcg(g, k) for g in rel])), 4)
        m["retrieval_mean_grade"] = round(float(np.mean([np.mean(g) for g in rel])), 3)
    return m


# ----------------------------------------------------------------------------------------------- human check
def export_annotations(rows: list[dict], path: str) -> int:
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        # the annotator sees what the judge saw (claim + cited abstracts) but not the judge's verdict first:
        # fill `human` with supported / partial / unsupported, then compare with --agreement
        w.writerow(["topic_id", "claim", "cited_abstracts", "human", "judge_verdict"])
        for r in rows:
            ev = r.get("evidence", [])
            for c in r.get("claims", []):
                cited = "\n\n".join(f"[{i}] {ev[i - 1].get('text', '')}" for i in c["evidence_ids"] if i <= len(ev))
                w.writerow([r["topic_id"], c["claim"], cited, "", c["verdict"]])
                n += 1
    return n


def cohen_kappa(a: list[str], b: list[str]) -> float:
    labels = sorted(set(a) | set(b))
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(lab) / n) * (b.count(lab) / n) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(path: str) -> dict:
    rows = [r for r in csv.DictReader(open(path)) if r.get("human", "").strip()]
    if not rows:
        raise SystemExit(f"no filled `human` column in {path}")
    j = [r["judge_verdict"].strip() for r in rows]
    h = [r["human"].strip().lower() for r in rows]
    return {"n": len(rows), "accuracy": round(sum(x == y for x, y in zip(j, h)) / len(rows), 3),
            "cohen_kappa": round(cohen_kappa(j, h), 3)}


# ----------------------------------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--topics", type=int, default=20, help="top-N topics of the current ranking")
    ap.add_argument("--k", type=int, default=5, help="evidence papers per explanation (as the api default)")
    ap.add_argument("--judge", action="store_true", help="LLM judge for faithfulness and retrieval relevance")
    ap.add_argument("--compare", action="store_true", help="also run the MS2 free-text prompt (A/B)")
    ap.add_argument("--export-annotations", help="CSV of judged claims for a human check")
    ap.add_argument("--agreement", help="CSV with a filled `human` column -> judge-human agreement, then exit")
    args = ap.parse_args(argv)
    if args.agreement:
        out = agreement(args.agreement)
        print(json.dumps(out, indent=2))
        return out
    if api.llm_backend() is None:
        raise SystemExit("set GOOGLE_CLOUD_PROJECT (Vertex AI) or GEMINI_API_KEY: there is nothing to evaluate "
                         "without an LLM (the template answer has no claims)")

    sid = api.latest("trends")
    topic_ids = [t["topic_id"] for t in api.data()["trends"]["topics"] if t["topic_id"] != -1][:args.topics]
    modes = [("structured", True)] + ([("free_text", False)] if args.compare else [])
    tracker = Tracker("explain_eval", sid, config={"topics": args.topics, "k": args.k, "judge": args.judge,
                                                   "model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash"),
                                                   "judge_model": os.environ.get("JUDGE_MODEL")})
    report = {"snapshot_id": sid, "rag_snapshot_id": api.latest("rag"),
              "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "topic_ids": topic_ids,
              "model": os.environ.get("GEMINI_MODEL", "gemini-3.5-flash"), "judge_model": os.environ.get("JUDGE_MODEL"),
              "modes": {}}
    all_rows = {}
    for name, on in modes:
        with structured_mode(on):
            rows = []
            for tid in topic_ids:
                try:
                    rows.append(run_one(tid, args.judge, args.k))
                except Exception as e:  # noqa: BLE001 - one bad topic must not lose the whole run
                    log.warning("topic %s failed: %s: %s", tid, type(e).__name__, e)
        all_rows[name] = rows
        m = aggregate(rows, args.k)
        report["modes"][name] = {"metrics": m, "rows": rows}
        log.info("[%s] %s", name, json.dumps(m))
        tracker.summary({f"{name}/{k}": v for k, v in m.items() if isinstance(v, (int, float))})

    out = api.DATA_ROOT / "eval" / "explain" / f"{sid}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    exp = api.DATA_ROOT / "experiments" / "explain_eval.jsonl"
    exp.parent.mkdir(parents=True, exist_ok=True)
    with exp.open("a") as f:
        for name in report["modes"]:
            f.write(json.dumps({"snapshot_id": sid, "created_at": report["created_at"], "mode": name,
                                "model": report["model"], **report["modes"][name]["metrics"]}, default=str) + "\n")
    if args.export_annotations:
        n = export_annotations(all_rows["structured"], args.export_annotations)
        log.info("wrote %d claims for human annotation to %s", n, args.export_annotations)
    tracker.finish()
    print(json.dumps({k: v["metrics"] for k, v in report["modes"].items()}, indent=2))
    return report


if __name__ == "__main__":
    main()
