"""Structured, citation-checked explanations for GET /api/topics/{topic_id}/explain.

MS2 asked Gemini for 3-4 free-text sentences and returned whatever came back. Nothing checked that the [n]
citations pointed at retrieved papers, or that the text said anything the papers support. This module adds
three things, all without extra LLM calls:

1. A JSON schema for Gemini's structured output (generationConfig.responseSchema): a summary, 1-3 drivers
   ("why is it rising"), each with the evidence ids it relies on, a self-reported confidence and an
   insufficient_evidence flag.
2. Deterministic citation checks on the answer: ids outside 1..len(evidence) (hallucinated citations) are
   removed and reported, drivers without a valid citation are flagged, and a lexical support score says how much
   of each claim's vocabulary appears in the papers it cites (a cheap proxy; the offline eval in
   api/eval_explain.py adds an LLM judge on top).
3. A calibrated confidence: the model's own confidence, capped by retrieval strength and the citation checks.
   An LLM saying "high" about weak or wrongly cited evidence is not shown as "high".

Everything here is pure Python on dicts, so it is unit-tested without FastAPI, Gemini or ChromaDB
(tests/test_grounding.py).
"""

from __future__ import annotations

import json
import os
import re

# ----------------------------------------------------------------------------------------------- schema
# Gemini responseSchema = an OpenAPI 3.0 schema subset (upper-case types). propertyOrdering makes the model
# write the summary last, after it has committed to drivers and citations.
EXPLANATION_SCHEMA: dict = {
    "type": "OBJECT",
    "properties": {
        "drivers": {
            "type": "ARRAY",
            "description": "1-3 concrete reasons why activity around the topic is rising.",
            "items": {
                "type": "OBJECT",
                "properties": {
                    "claim": {"type": "STRING", "description": "One sentence, supported by the cited papers."},
                    "evidence_ids": {"type": "ARRAY", "items": {"type": "INTEGER"},
                                     "description": "Numbers [n] of the evidence papers that support the claim."},
                },
                "required": ["claim", "evidence_ids"],
                "propertyOrdering": ["claim", "evidence_ids"],
            },
        },
        "confidence": {"type": "STRING", "enum": ["high", "medium", "low"],
                       "description": "How well the evidence supports the drivers."},
        "insufficient_evidence": {"type": "BOOLEAN",
                                  "description": "true if the papers do not explain this topic."},
        "summary": {"type": "STRING",
                    "description": "2-4 sentences for the app: what the topic is and why it is rising, citing [n]."},
    },
    "required": ["drivers", "confidence", "insufficient_evidence", "summary"],
    "propertyOrdering": ["drivers", "confidence", "insufficient_evidence", "summary"],
}

CONFIDENCE_LEVELS = ("low", "medium", "high")

# Retrieval-strength caps on the confidence (cosine similarity of the best evidence chunk). Defaults are for
# all-MiniLM-L6-v2 on the paper index; tune them with the offline eval (docs/rag_eval.md), not by feel.
SIM_MEDIUM = float(os.environ.get("EXPLAIN_SIM_MEDIUM", "0.35"))  # best chunk below this -> at most "low"
SIM_HIGH = float(os.environ.get("EXPLAIN_SIM_HIGH", "0.50"))  # best chunk below this -> at most "medium"
SUPPORT_MIN = float(os.environ.get("EXPLAIN_SUPPORT_MIN", "0.25"))  # lexical support below this = weak claim


# ----------------------------------------------------------------------------------------------- prompt
def evidence_line(i: int, e: dict) -> str:
    """One numbered evidence line. Same format as MS2 so the prompt stays comparable across versions."""
    return f"[{i + 1}] ({e.get('platform')} {e.get('community')} {e.get('day')}) {e.get('text')}"


def build_prompt(meta: dict, trend: dict, evidence: list[dict]) -> str:
    stats = {k: trend.get(k) for k in ("volume_7d", "growth_wow", "unique_authors_7d", "cross_platform")}
    return (
        "You explain emerging AI/ML research trends to researchers. Use ONLY the numbered evidence papers below; "
        "do not use outside knowledge. Every driver must cite at least one evidence number that directly supports "
        "it. If the papers do not explain why this topic is rising, set insufficient_evidence to true, give fewer "
        "drivers and use confidence \"low\" instead of guessing. In the summary (2-4 sentences: what the topic is "
        "and why activity around it is rising), cite papers inline as [1], [2].\n\n"
        f"Topic label: {meta.get('label', '')}\n"
        f"Topic keywords: {', '.join(meta.get('keywords', []))}\n"
        f"Trend stats: {json.dumps(stats)}\n\n"
        "Evidence papers:\n"
        + "\n".join(evidence_line(i, e) for i, e in enumerate(evidence))
    )


# ----------------------------------------------------------------------------------------------- parsing
_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$", re.IGNORECASE)


def parse_structured(text: str) -> dict | None:
    """The model's JSON answer as a dict, or None if it is not the expected object (e.g. plain text from a
    model or proxy that ignored responseSchema). Tolerates ```json fences."""
    try:
        obj = json.loads(_FENCE.sub("", text or ""))
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("summary"), str) or not isinstance(obj.get("drivers"), list):
        return None
    return obj


# ----------------------------------------------------------------------------------------------- checks
_STOP = set("""a an and are as at be been being but by can could did do does for from had has have how in into is it
its may might more most of on or our such than that the their them then there these they this those through to
under up use used using via was we were what when where which while who why will with within without would you
your also both each new paper papers approach approaches method methods model models show shows propose proposed
results based work topic research researchers rising activity""".split())
_WORD = re.compile(r"[a-z][a-z0-9\-]+")
_CITE = re.compile(r"\[(\d+)\]")


def content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall((text or "").lower()) if w not in _STOP and len(w) > 2}


def lexical_support(claim: str, cited_texts: list[str]) -> float:
    """Share of the claim's content words that occur in the cited evidence (0..1). A claim whose vocabulary is
    absent from its sources is likely unsupported; a high score does not prove support (that is what the LLM
    judge in the offline eval is for). Light stemming: a word also matches its first 5 letters."""
    words = content_words(claim)
    if not words:
        return 0.0
    src = content_words(" ".join(cited_texts))
    stems = {w[:5] for w in src}
    hit = sum(1 for w in words if w in src or w[:5] in stems)
    return round(hit / len(words), 3)


def _ids(v) -> list[int]:
    out = []
    for x in v if isinstance(v, list) else []:
        try:
            out.append(int(x))
        except (TypeError, ValueError):
            continue
    return out


def check_citations(structured: dict | None, text: str, evidence: list[dict]) -> tuple[dict | None, dict]:
    """Validate the answer against the evidence list.

    Returns (clean, report). `clean` is the structured answer with invalid ids removed and each driver annotated
    with its papers and support score (None for a plain-text answer). `report` holds the metrics the offline
    eval aggregates; the same numbers are logged per request so Cloud Logging can chart them."""
    n = len(evidence)
    valid = lambda i: 1 <= i <= n  # noqa: E731
    report: dict = {"n_evidence": n, "structured": structured is not None, "invalid_ids": [], "cited_ids": [],
                    "n_claims": 0, "claims_with_citation": 0, "weak_claims": 0, "mean_support": None}
    summary_ids = [int(x) for x in _CITE.findall(text or "")]
    if structured is None:
        # plain-text fallback: only the inline [n] markers can be checked
        report["invalid_ids"] = sorted({i for i in summary_ids if not valid(i)})
        report["cited_ids"] = sorted({i for i in summary_ids if valid(i)})
        report["ok"] = not report["invalid_ids"] and bool(report["cited_ids"])
        return None, report

    drivers, supports, invalid, cited = [], [], set(), set()
    for d in structured.get("drivers") or []:
        if not isinstance(d, dict) or not str(d.get("claim", "")).strip():
            continue
        ids = _ids(d.get("evidence_ids"))
        invalid |= {i for i in ids if not valid(i)}
        ok_ids = sorted({i for i in ids if valid(i)})
        cited |= set(ok_ids)
        support = lexical_support(d["claim"], [evidence[i - 1].get("text", "") for i in ok_ids]) if ok_ids else 0.0
        supports.append(support)
        drivers.append({
            "claim": d["claim"].strip(),
            "evidence_ids": ok_ids,
            "papers": [{"id": i, "paper_id": evidence[i - 1].get("post_id"), "title": evidence[i - 1].get("title"),
                        "url": evidence[i - 1].get("url")} for i in ok_ids],
            "support": support,
            "supported": bool(ok_ids) and support >= SUPPORT_MIN,
        })
    invalid |= {i for i in summary_ids if not valid(i)}
    cited |= {i for i in summary_ids if valid(i)}
    report.update(
        invalid_ids=sorted(invalid), cited_ids=sorted(cited), n_claims=len(drivers),
        claims_with_citation=sum(1 for d in drivers if d["evidence_ids"]),
        weak_claims=sum(1 for d in drivers if not d["supported"]),
        mean_support=round(sum(supports) / len(supports), 3) if supports else None,
    )
    report["ok"] = (not report["invalid_ids"] and report["n_claims"] > 0
                    and report["claims_with_citation"] == report["n_claims"])
    clean = {
        "summary": strip_invalid_markers(structured.get("summary", ""), n),
        "drivers": drivers,
        "model_confidence": structured.get("confidence") if structured.get("confidence") in CONFIDENCE_LEVELS else None,
        "insufficient_evidence": bool(structured.get("insufficient_evidence", False)),
    }
    return clean, report


def strip_invalid_markers(text: str, n: int) -> str:
    """Remove [k] markers that do not point at a retrieved paper, so the app never links a citation to nothing."""
    out = _CITE.sub(lambda m: m.group(0) if 1 <= int(m.group(1)) <= n else "", text or "")
    return re.sub(r"\s+([.,;])", r"\1", re.sub(r" {2,}", " ", out)).strip()


def calibrate_confidence(model_conf: str | None, report: dict, evidence: list[dict],
                         insufficient: bool = False) -> tuple[str, list[str]]:
    """Final confidence = the model's confidence, lowered by rules that the model cannot talk its way around.
    Returns (level, reasons) so the app and the logs can say why a confidence was lowered."""
    level = model_conf if model_conf in CONFIDENCE_LEVELS else "medium"
    cap, reasons = "high", []

    def lower(to: str, why: str):
        nonlocal cap
        if CONFIDENCE_LEVELS.index(to) < CONFIDENCE_LEVELS.index(cap):
            cap = to
        reasons.append(why)

    best = max((float(e.get("similarity") or 0) for e in evidence), default=0.0)
    if insufficient:
        lower("low", "model reported insufficient evidence")
    if report.get("invalid_ids"):
        lower("low", f"citations to papers that were not retrieved: {report['invalid_ids']}")
    if report.get("n_claims") and report.get("claims_with_citation", 0) < report["n_claims"]:
        lower("low", "a driver has no valid citation")
    if best < SIM_MEDIUM:
        lower("low", f"weak retrieval (best similarity {best:.2f} < {SIM_MEDIUM})")
    elif best < SIM_HIGH:
        lower("medium", f"moderate retrieval (best similarity {best:.2f} < {SIM_HIGH})")
    if report.get("weak_claims"):
        lower("medium", f"{report['weak_claims']} claim(s) with low lexical support")
    final = CONFIDENCE_LEVELS[min(CONFIDENCE_LEVELS.index(level), CONFIDENCE_LEVELS.index(cap))]
    return final, reasons if final != level else []


def ground(text: str, evidence: list[dict]) -> dict:
    """Model output -> the fields /explain adds to its response: explanation (display text), structured (or
    None for a plain-text answer) and citation_check."""
    structured = parse_structured(text)
    clean, report = check_citations(structured, text, evidence)
    if clean is None:
        return {"explanation": (text or "").strip(), "structured": None, "citation_check": report}
    conf, reasons = calibrate_confidence(clean["model_confidence"], report, evidence, clean["insufficient_evidence"])
    clean["confidence"] = conf
    clean["confidence_reasons"] = reasons
    # an empty summary (rare, schema allows "") falls back to the checked claims so the app always has text
    shown = clean["summary"] or " ".join(d["claim"] + "".join(f" [{i}]" for i in d["evidence_ids"])
                                         for d in clean["drivers"])
    return {"explanation": shown, "structured": clean, "citation_check": report}
