"""Precompute the "why is it rising" explanations of the top topics (run after trends and rag).

    python -m api.precompute            # in the api image / venv; `just precompute-explanations`

Why: between two pipeline runs a topic's explanation cannot change (same trend numbers, same retrieved papers, same
prompt), but the api used to retrieve and call Gemini on every click. This step makes each call once per snapshot:
for the first `explanations.top_n` topics of trends.json it runs the same function the api uses for a live
request (api.main.explain_live) and writes

    explanations/<trends sid>/explanations.json   {version, trends_snapshot, rag_snapshot, model, k, created_at,
                                                    topics: {"<topic_id>": <the /explain response>}}
    explanations/<trends sid>/manifest.json       params, parents (trends, rag), file hash, metrics

and pushes the folder to the bucket. The api looks for the file of the trends snapshot it serves (no LATEST
pointer: the folder name is the trends snapshot id) and falls back to a live call for anything that is not in it.

Rules
  * Only real LLM answers are stored. A topic whose call failed (after `retries`) or that has no evidence is left
    out, so the api tries it live instead of showing a template for the whole day.
  * `k` (number of evidence papers) must be the value the frontend asks for (`/explain?k=4`), otherwise the api
    does not use the stored answer.
  * No LLM configured (no GOOGLE_CLOUD_PROJECT / GEMINI_API_KEY): nothing is written, exit code 0, so the step can
    sit in `just run` on a laptop without credentials.
  * LLM configured but every call failed: exit code 1 (credentials, quota or an outage: worth an alert).

Runs with the same environment as the api (DATA_BUCKET, GOOGLE_CLOUD_PROJECT / GOOGLE_CLOUD_LOCATION,
GEMINI_MODEL, CHROMA_HOST) and needs write access to the bucket, e.g. as trainer-sa.
EXPLANATIONS_TOP_N=3 tries it on the first 3 topics (a later full run replaces the file).
"""

from __future__ import annotations

import json
import os
import sys
import time

from fastapi import HTTPException
from rp_common import Manifest, get_logger, load_config, remote, stage_dir, write_manifest

from api import main as m

log = get_logger("explanations")
VERSION = "explanations-v1"
DEFAULTS = {"top_n": 50, "k": 4, "retries": 1, "delay_seconds": 0.5}


def settings() -> dict:
    """configs/pipeline.yaml `explanations`; EXPLANATIONS_TOP_N overrides top_n (a first try on 3 topics)."""
    cfg = {**DEFAULTS, **(load_config().get("explanations") or {})}
    if os.environ.get("EXPLANATIONS_TOP_N"):
        cfg["top_n"] = int(os.environ["EXPLANATIONS_TOP_N"])
    return cfg


def add_parent(manifest: Manifest, stage: str, snapshot_id: str) -> None:
    """Record an upstream snapshot in the manifest. The api only downloads the data files of a snapshot, so the
    parent's manifest.json is pulled here; if there is none (an old snapshot) the parent is recorded without its
    file hashes instead of losing the answers that were just generated."""
    try:
        remote.pull(f"{stage}/{snapshot_id}/manifest.json", root=m.DATA_ROOT)
        manifest.add_parent(stage, snapshot_id, root=m.DATA_ROOT)
    except Exception as e:  # noqa: BLE001 - lineage detail only; never fail the step after the LLM calls
        log.warning("no manifest for %s/%s (%s: %s) -> parent recorded without file hashes", stage, snapshot_id,
                    type(e).__name__, e)
        manifest.parents.append({"stage": stage, "snapshot_id": snapshot_id, "files": {}})


def run(cfg: dict | None = None) -> dict:
    """Build and write the file. Returns the metrics (also in the manifest); status is one of
    written / skipped_no_llm / nothing_to_store / all_failed."""
    cfg = cfg or settings()
    top_n, k = int(cfg["top_n"]), int(cfg["k"])
    sid, rag_sid = m.latest("trends"), m.latest("rag")
    d = m.data()
    ids = [t["topic_id"] for t in d["trends"]["topics"][:top_n] if t["topic_id"] in d["topics"]]
    metrics = {"topics_requested": len(ids), "stored": 0, "llm_failed": 0, "no_evidence": 0}
    if m.llm_backend() is None:
        log.info("no LLM configured (GOOGLE_CLOUD_PROJECT / GEMINI_API_KEY) -> nothing to precompute")
        return {**metrics, "status": "skipped_no_llm"}
    log.info("precomputing explanations: trends %s, rag %s, %d topics, k=%d", sid, rag_sid, len(ids), k)
    topics: dict[str, dict] = {}
    for i, topic_id in enumerate(ids):
        out: dict = {}
        for attempt in range(int(cfg["retries"]) + 1):
            out = m.explain_live(d, topic_id, k)
            if out.get("llm") or not out.get("llm_error") or attempt == int(cfg["retries"]):
                break
            time.sleep(2 * (attempt + 1))
        if out.get("llm"):
            topics[str(topic_id)] = out
        elif out.get("llm_error"):
            metrics["llm_failed"] += 1
            log.warning("topic %s: LLM failed (%s) -> not stored, the api will try it live", topic_id, out["llm_error"])
        else:
            metrics["no_evidence"] += 1
        if (i + 1) % 10 == 0:
            log.info("%d / %d topics done", i + 1, len(ids))
        if cfg["delay_seconds"]:
            time.sleep(float(cfg["delay_seconds"]))
    metrics["stored"] = len(topics)
    if not topics:
        status = "all_failed" if metrics["llm_failed"] else "nothing_to_store"
        log.warning("no explanation to store (%s): %s", status, metrics)
        return {**metrics, "status": status}

    manifest = Manifest(snapshot_id=sid, stage=m.EXPLAIN_STAGE, params={**cfg, "version": VERSION})
    for stage, parent in (("trends", sid), ("rag", rag_sid)):
        add_parent(manifest, stage, parent)
    model = next(iter(topics.values()))["llm"]
    out_dir = stage_dir(m.EXPLAIN_STAGE, sid, root=m.DATA_ROOT)
    path = out_dir / "explanations.json"
    path.write_text(json.dumps({"version": VERSION, "trends_snapshot": sid, "rag_snapshot": rag_sid, "model": model,
                                "k": k, "created_at": manifest.created_at, "topics": topics}, ensure_ascii=False))
    manifest.add_file(path, rows=len(topics))
    manifest.metrics = {**metrics, "model": model}
    write_manifest(manifest, root=m.DATA_ROOT)
    remote.push(f"{m.EXPLAIN_STAGE}/{sid}", root=m.DATA_ROOT)
    log.info("wrote %s: %d of %d topics (%d LLM failures, %d without evidence)", path, len(topics), len(ids),
             metrics["llm_failed"], metrics["no_evidence"])
    return {**metrics, "status": "written"}


def main() -> int:
    try:
        result = run()
    except HTTPException as e:  # api.main.latest(): the upstream stage has not run
        log.error("cannot precompute explanations: %s", e.detail)
        return 1
    return 1 if result["status"] == "all_failed" else 0


if __name__ == "__main__":
    sys.exit(main())
