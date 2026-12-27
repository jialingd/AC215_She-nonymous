"""ResearchPulse backend API (FastAPI; docker compose locally, Cloud Run in MS3).

Serves the pipeline outputs to the frontend:
  GET  /health                       liveness + which data snapshot is loaded + whether the watchlist is writable
  GET  /api/meta                     data versions (snapshot ids + manifests summary) + data freshness (monitoring)
  GET  /api/trends?limit=10          Screen 1: ranked emerging-topic cards (the LSTM's batch predictions)
  GET  /api/topics/{topic_id}        Screen 2: topic detail (growth curve, posts, papers)
  GET  /api/topics/{topic_id}/explain  evidence-grounded explanation (RAG retrieval + Gemini, template fallback);
                                     served from explanations/<sid>/ when the pipeline precomputed it
  GET  /api/search?q=...&k=5         RAG retrieval from the paper knowledge base
  GET/POST/DELETE /api/watchlist     Screen 3: researcher watchlist (in-memory; writes are off on the public URL)
  GET  /api/hot?limit=10             "Hot right now" (Emerging trends): discussion topics of the last 7 days (trends/<sid>/hot.json)
  GET  /api/hot/hf-trending?limit=5  "Hot articles" (For you screen): Hugging Face's own trending articles (cached 1 h; api/hot.py)
  POST /mcp                          remote MCP server (Streamable HTTP) with the same read-only tools (api/mcp_server.py)

Design points the code below explains in place:
  * Predictions are batch: the pipeline writes trends.json, the api only serves it. Nothing is trained or scored
    per request; the only live model call is Gemini in /explain, and the retriever embeds the query (MiniLM; since
    MS5 the fine-tuned model the rag manifest names, see query_encoder()). /explain itself is batch too when
    `python -m api.precompute` ran for the snapshot: the answer is read from a file (precomputed_explanations()).
  * Data arrives through the shared GCS bucket, never through a redeploy: with DATA_BUCKET set the api re-reads
    each stage's LATEST pointer at most once a minute (latest()) and lru_cache(maxsize=1) keyed by snapshot id
    swaps the data in memory (_load / _retriever).
  * The same image runs everywhere; only the environment differs (CHROMA_HOST, GOOGLE_CLOUD_PROJECT,
    WATCHLIST_WRITE, DATA_BUCKET). See src/api-service/README.md for the full table.
  * Failures degrade instead of 500: an unreachable bucket keeps the cached snapshot, a failed Gemini call
    returns the template with `llm_error`, stale data is flagged in /api/meta and logged as a WARNING.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from functools import lru_cache

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from rp_common import DATA_ROOT, get_logger, load_config, remote
from rp_common.embeddings import Embedder

log = get_logger("api")
app = FastAPI(title="ResearchPulse API", version="0.2.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# --------------------------------------------------------------------------- monitoring: one log line per request
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Request logging (MS3 monitoring). One line per request with method, path, status and latency.

    On Cloud Run the logger writes JSON (rp_common.logging_utils) and the `httpRequest` extra lands in Cloud
    Logging's structured httpRequest field, so Logs Explorer can filter on `httpRequest.status>=500` or
    `httpRequest.latency>"2s"`; locally it is a plain text line in `docker compose logs api`. 4xx is WARNING
    (bad input or unknown topic), 5xx and unhandled exceptions are ERROR; the exception is re-raised so FastAPI
    still answers 500. The `trace` field links the line to the Cloud Run request log of the same request.
    """
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    except Exception:  # noqa: BLE001 - log every failure, never swallow it
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        raise
    finally:
        latency = time.perf_counter() - t0
        http = {"requestMethod": request.method, "requestUrl": str(request.url), "status": status,
                "latency": f"{latency:.3f}s", "remoteIp": request.client.host if request.client else None,
                "userAgent": request.headers.get("user-agent")}
        extra: dict = {"httpRequest": http, "latency_ms": round(latency * 1000, 1), "path": request.url.path}
        trace = request.headers.get("x-cloud-trace-context", "").split("/")[0]
        project = os.environ.get("GOOGLE_CLOUD_PROJECT") or os.environ.get("GCP_PROJECT")
        if trace and project:
            extra["logging.googleapis.com/trace"] = f"projects/{project}/traces/{trace}"
        level = logging.ERROR if status >= 500 else logging.WARNING if status >= 400 else logging.INFO
        log.log(level, "%s %s -> %d in %.0f ms", request.method, request.url.path, status, latency * 1000, extra=extra)
# In-memory watchlist: shared by all users and lost on restart, and on Cloud Run each instance has its own copy.
# Good enough for the demo; persistent per-user storage is in TODO.md. On the public URL writes are disabled
# (WATCHLIST_WRITE, see require_watchlist_write), so anonymous visitors cannot change what the demo shows.
WATCHLIST: set[int] = set()
PLATFORMS = ("hn", "arxiv", "hf")  # per-source columns in trends/topic_daily.parquet


# --------------------------------------------------------------------------- data access
_LATEST_CHECKED: dict[str, float] = {}


def latest(stage: str) -> str:
    # With DATA_BUCKET set, the stage's LATEST pointer is re-read from the bucket at most once a minute; a new
    # snapshot id then changes the lru_cache key of _load() / _retriever(), so new data is served without a restart.
    if remote.enabled() and time.time() - _LATEST_CHECKED.get(stage, 0) > 60:
        try:
            remote.pull_latest(stage)  # a new pipeline run in the bucket is picked up within a minute
        except Exception as e:  # noqa: BLE001 - keep serving the cached snapshot if the bucket is unreachable
            log.warning("could not refresh %s/LATEST from the bucket: %s", stage, e)
        _LATEST_CHECKED[stage] = time.time()
    p = DATA_ROOT / stage / "LATEST"
    if not p.exists():
        raise HTTPException(503, f"No '{stage}' data yet - run the pipeline first (just run)")
    return p.read_text().strip()


# Loaded once per snapshot id and kept in memory. topics/ and trends/ share the snapshot id (both stages write
# under the processed snapshot id). The inner merge keeps only posts that this snapshot's topic model assigned;
# warehouse/posts.parquet itself is not versioned per snapshot.
# maxsize=1: one snapshot in memory. Each entry holds the whole warehouse; on Cloud Run an instance can live
# through many nightly updates and the old entries would add up to an OOM (on the VM the api was restarted nightly).
@lru_cache(maxsize=1)
def _load(snapshot_id: str) -> dict:
    remote.pull(*(f"trends/{snapshot_id}/{f}" for f in ("trends.json", "topic_daily.parquet")),
                *(f"topics/{snapshot_id}/{f}" for f in ("topics.json", "doc_topics.parquet")),
                "warehouse/posts.parquet")
    trends = json.loads((DATA_ROOT / "trends" / snapshot_id / "trends.json").read_text())
    topics = {t["topic_id"]: t for t in json.loads((DATA_ROOT / "topics" / snapshot_id / "topics.json").read_text())}
    for t in list(topics.values()) + list(trends.get("topics", [])):  # trends.json repeats label + keywords
        clean_topic_words(t)
    daily = pd.read_parquet(DATA_ROOT / "trends" / snapshot_id / "topic_daily.parquet")
    posts = pd.read_parquet(DATA_ROOT / "warehouse" / "posts.parquet").merge(
        pd.read_parquet(DATA_ROOT / "topics" / snapshot_id / "doc_topics.parquet"), on="post_id")
    related = _read_related(snapshot_id)  # None for snapshots made before related.json
    log.info("loaded snapshot %s: %d topics, %d posts", snapshot_id, len(topics), len(posts))
    return {"trends": trends, "topics": topics, "daily": daily, "posts": posts, "related": related}


def is_url_debris(keyword: str) -> bool:
    """True for a topic keyword that is the remains of a link, e.g. "httpswwwthevergecomaiartificialintelligence..."
    or "carmackstatus2032460578669691171". BERTopic removes punctuation before counting words, so a url in a post
    used to collapse into one long "word" that could win the c-TF-IDF ranking (fixed in topic_model for new
    snapshots; this keeps the snapshots that already exist readable)."""
    return any(len(w) > 22 or w.startswith(("http", "www")) or re.search(r"\d{6,}", w) for w in keyword.split())


def clean_topic_words(t: dict) -> None:
    """Drop url debris from a topic's keywords and, if the label contained any, rebuild it from the first three
    keywords that are left (the label is "kw1 / kw2 / kw3" by construction). Edits `t` in place."""
    kws = t.get("keywords")
    if not isinstance(kws, list) or not any(is_url_debris(k) for k in kws):
        return
    kept = [k for k in kws if not is_url_debris(k)]
    if not kept:
        return
    t["keywords"] = kept
    label = t.get("label") or ""
    if any(is_url_debris(part) for part in label.split(" / ")):
        t["label"] = " / ".join(kept[:3])


def _read_related(snapshot_id: str) -> dict | None:
    """trends/<sid>/related.json (semantic + time-series related topics), or None if this snapshot has none."""
    rel = f"trends/{snapshot_id}/related.json"
    try:
        remote.pull(rel)
    except Exception as e:  # noqa: BLE001 - an older snapshot without the file: use the keyword fallback
        log.warning("could not pull %s (%s) -> related topics fall back to keyword overlap", rel, e)
    p = DATA_ROOT / rel
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text())
    except ValueError as e:
        log.warning("%s is not valid JSON (%s) -> keyword fallback", rel, e)
        return None


def related_topics(d: dict, topic_id: int, meta: dict, k: int = 5) -> list[dict]:
    """Related topics of one topic.

    Primary: related.json from the trends stage (trends/related.py): centered cosine of the topics' MiniLM
    centroids + correlation of the daily share series, with lead-lag; every row says why (`reasons`).
    Fallback (snapshot made before related.json): shared c-TF-IDF keywords, as in MS3."""
    rel = d.get("related")
    if rel and str(topic_id) in rel.get("topics", {}):
        return [{**r, "method": rel.get("version")} for r in rel["topics"][str(topic_id)][:k]]
    kw = set(meta["keywords"])
    rows = sorted(({"topic_id": t, "label": m["label"], "overlap": len(kw & set(m["keywords"])),
                    "reasons": ["shared_keywords"], "method": "keyword_overlap"}
                   for t, m in d["topics"].items() if t not in (topic_id, -1)),
                  key=lambda r: -r["overlap"])[:k]
    return [r for r in rows if r["overlap"] > 0]


def data() -> dict:
    return _load(latest("trends"))


@lru_cache(maxsize=1)
def _retriever(snapshot_id: str):
    remote.pull(f"rag/{snapshot_id}/manifest.json", f"rag/{snapshot_id}/embedder.joblib")
    manifest = json.loads((DATA_ROOT / "rag" / snapshot_id / "manifest.json").read_text())
    # empty knowledge base: rag wrote collection_name=None -> retrieve() returns [] and /explain says so
    if not manifest["params"].get("collection_name"):
        return None  # the knowledge base was empty when rag ran: no papers to retrieve yet
    import chromadb

    emb = query_encoder(manifest)
    # load() is a no-op for fastembed and restores the fitted TF-IDF+SVD model for the tfidf backend.
    emb.load(DATA_ROOT / "rag" / snapshot_id / "embedder.joblib")
    # Where the vectors are depends on how the api runs; the environment decides, the code below is the same:
    #   CHROMA_HOST set   docker-compose / VM: the Chroma *server* container the rag stage wrote to
    #   CHROMA_HOST unset Cloud Run: no server exists, so use the file-based copy rag exported to rag/<sid>/chroma/
    #                     (pulled from the bucket like every other snapshot file; see rag.main.export_embedded)
    host = os.environ.get("CHROMA_HOST")
    if host:
        client = chromadb.HttpClient(host=host, port=int(os.environ.get("CHROMA_PORT", "8000")))
    else:
        # folder name comes from the rag manifest (metrics.embedded_dir), with "chroma" as the default
        embedded = DATA_ROOT / "rag" / snapshot_id / manifest["metrics"].get("embedded_dir", "chroma")
        remote.pull(f"rag/{snapshot_id}/{embedded.name}")  # no-op without DATA_BUCKET or when already cached
        if not embedded.exists():
            # a rag snapshot from before the export existed: say what to do instead of failing inside chromadb
            raise HTTPException(503, f"rag snapshot {snapshot_id} has no embedded index ({embedded.name}/): "
                                     "rerun the rag stage with the current code, or set CHROMA_HOST")
        client = chromadb.PersistentClient(path=str(embedded))
        _drop_old_embedded(snapshot_id)  # keep only this snapshot's index on disk (disk = memory on Cloud Run)
    # same collection name as the indexer (model name is part of it); cosine space -> similarity = 1 - distance
    return emb, client.get_collection(manifest["params"]["collection_name"])


def query_encoder(manifest: dict) -> Embedder:
    """The encoder that built this rag index, read from its manifest (MS5), not from the api's own config: a query
    must live in the same vector space as the chunks, so the api follows rag/LATEST and switches encoder together
    with the index (an old index keeps its base model, a new one gets the fine-tuned model it was built with).
    The config is only the fallback for manifests that name no model.

    A fine-tuned model (embedding_model = models/embedding/<sid>/onnx) is opened from the copy baked into the image
    ($FASTEMBED_CACHE_PATH, no download on a cold start), else pulled from the bucket. Its model.onnx must have the
    sha256 rag recorded (embedding_model_sha256); otherwise retrieval answers 503 instead of returning neighbours
    from a different vector space."""
    cfg = load_config()["rag"]
    p = manifest.get("params") or {}
    emb = Embedder(p.get("embedding_backend") or cfg["embedding_backend"],
                   p.get("embedding_model") or cfg["embedding_model"])
    want = p.get("embedding_model_sha256")
    if want:
        try:
            got = emb.model_sha256()
        except FileNotFoundError as e:  # neither baked into the image nor in the bucket
            raise HTTPException(503, f"query encoder unavailable: {e}") from e
        if got != want:
            raise HTTPException(503, f"query encoder {emb.model_name} (sha256 {str(got)[:12]}) is not the model that "
                                     f"built the rag index (sha256 {want[:12]}): rebuild the api image or rerun rag")
        log.info("rag query encoder: %s (%s, sha256 %s)", emb.model_name, emb.model_dir, want[:12])
    return emb


def _drop_old_embedded(keep: str) -> None:
    """Delete the embedded indexes of other rag snapshots from the local cache: on Cloud Run the filesystem
    counts against the instance's memory, and an instance can live through many nightly updates."""
    import shutil

    # rag/<other sid>/chroma/ folders are only ever a cache of the bucket, so deleting them loses nothing
    for d in (DATA_ROOT / "rag").glob("*/chroma"):
        if d.parent.name != keep:
            shutil.rmtree(d, ignore_errors=True)


def retrieve(q: str, k: int = 5, topic_id: int | None = None) -> list[dict]:
    r = _retriever(latest("rag"))
    if r is None:
        return []
    emb, col = r
    where = {"topic_id": topic_id} if topic_id is not None else None
    res = col.query(query_embeddings=[emb.embed([q])[0].tolist()], n_results=k, where=where,
                    include=["documents", "metadatas", "distances"])
    # cosine distance -> similarity; metadata uses the post fields (platform, community, day, url) so the frontend
    # renders papers and posts with the same code
    return [{"similarity": round(1 - d, 4), "text": doc, **md}
            for doc, md, d in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]


def post_card(r) -> dict:
    # title: the clean headline (for HN the story title; `text` is title + Ask/Show text + the linked urls)
    title = getattr(r, "title", None)
    return {"post_id": r.post_id, "platform": r.platform, "community": r.community,
            "title": title if isinstance(title, str) and title else None,
            "created_at": r.created_at.isoformat(), "text": r.text[:400], "score": int(r.score),
            "num_comments": int(r.num_comments), "url": r.url}


# --------------------------------------------------------------------------- endpoints
@app.get("/health")
def health():
    try:
        snap = latest("trends")
    except HTTPException:
        snap = None
    return {"status": "ok", "trends_snapshot": snap, "watchlist_writable": watchlist_writable()}


@app.get("/api/meta")
def meta():
    """Data versions per stage plus a freshness summary (rules-based data monitoring, also logged as WARNING).

    `freshness`: age of the newest trends snapshot in hours and whether it is stale (older than STALE_AFTER_HOURS,
    i.e. the nightly run did not happen), `data_until` = last day in the warehouse (the 7-day collection lag means
    this is ~7 days before today by design). `warehouse_vs_snapshot`: the api joins the *current* warehouse/posts.parquet
    with the topics of the trends snapshot (the warehouse is not versioned per snapshot), so when the nightly run
    fails after preprocessing the warehouse is newer than the topics; both times are shown so this is visible."""
    out = {}
    for stage in ("raw", "processed", "topics", "trends", "rag"):
        try:
            sid = latest(stage)
            remote.pull(f"{stage}/{sid}/manifest.json")
            m = json.loads((DATA_ROOT / stage / sid / "manifest.json").read_text())
            out[stage] = {"snapshot_id": sid, "created_at": m["created_at"], "metrics": m.get("metrics"),
                          "code_version": m.get("code_version")}
        except HTTPException:
            out[stage] = None
    out["freshness"] = freshness(out)
    out["model_monitoring"] = model_monitoring(out)
    return out


def model_monitoring(stages: dict) -> dict | None:
    """trends/<sid>/monitoring.json of the served snapshot (trends/monitoring.py): input drift, prediction drift,
    realized precision@k. Never raises. Each alert is logged again as a WARNING "model monitoring: ..." so the
    Cloud Monitoring policy also fires from the api (scripts/setup_alerts.sh)."""
    tr = stages.get("trends")
    if not tr:
        return None
    rel = f"trends/{tr['snapshot_id']}/monitoring.json"
    try:
        remote.pull(rel)
        m = json.loads((DATA_ROOT / rel).read_text())
    except Exception:  # noqa: BLE001 - snapshot from before monitoring, or unreadable: no section, no error
        return None
    for alert in m.get("alerts", []):
        log.warning("model monitoring: %s (snapshot %s)", alert, tr["snapshot_id"])
    fd, pd_ = m.get("feature_drift") or {}, m.get("prediction_drift") or {}
    return {"status": m.get("status"), "alerts": m.get("alerts", []), "thresholds": m.get("thresholds"),
            "feature_psi": fd.get("psi"), "max_feature_psi": fd.get("max_psi"), "drifted_features": fd.get("alert"),
            "score_psi": pd_.get("psi"), "realized": m.get("realized"),
            "realized_history": m.get("realized_history", [])}
STALE_AFTER_HOURS = float(os.environ.get("STALE_AFTER_HOURS", "36"))  # nightly run + slack


def freshness(stages: dict) -> dict:
    """Rules-based checks on the manifests already collected by meta(); never raises (monitoring must not break
    the endpoint). Logged at WARNING level when stale so Cloud Logging can alert on it."""
    from datetime import datetime, timezone

    f: dict = {"stale_after_hours": STALE_AFTER_HOURS, "stale": None, "snapshot_age_hours": None,
               "data_until": None, "warehouse_vs_snapshot": None, "rows": {}}
    now = datetime.now(timezone.utc)

    def parse(ts: str | None):
        try:
            return datetime.fromisoformat(ts.replace("Z", "+00:00")) if ts else None
        except ValueError:
            return None

    tr = stages.get("trends")
    if tr and parse(tr["created_at"]):
        f["snapshot_age_hours"] = round((now - parse(tr["created_at"])).total_seconds() / 3600, 1)
        f["stale"] = f["snapshot_age_hours"] > STALE_AFTER_HOURS
    pr = stages.get("processed")
    if pr and pr.get("metrics"):
        f["data_until"] = (pr["metrics"].get("date_range") or [None, None])[1]
        f["rows"]["warehouse"] = pr["metrics"].get("warehouse_rows")
        if tr and parse(pr["created_at"]) and parse(tr["created_at"]):
            # minutes between the newest warehouse write and the trends snapshot the api serves
            f["warehouse_vs_snapshot"] = {"warehouse_at": pr["created_at"], "snapshot_at": tr["created_at"],
                                          "warehouse_newer": parse(pr["created_at"]) > parse(tr["created_at"])}
    for stage, key in (("topics", "n_topics"), ("rag", "chunks")):
        st = stages.get(stage)
        if st and st.get("metrics") and st["metrics"].get(key) is not None:
            f["rows"][stage] = st["metrics"][key]
    if f["stale"]:
        log.warning("data is stale: trends snapshot %s is %.1f h old (limit %.0f h)", tr["snapshot_id"],
                    f["snapshot_age_hours"], STALE_AFTER_HOURS)
    if f["warehouse_vs_snapshot"] and f["warehouse_vs_snapshot"]["warehouse_newer"]:
        log.warning("warehouse (%s) is newer than the served trends snapshot (%s): did a nightly run fail after "
                    "preprocessing?", pr["created_at"], tr["created_at"])
    return f


@app.get("/api/trends")
def trends(limit: int = Query(10, ge=1, le=100)):
    t = data()["trends"]
    return {**t, "topics": t["topics"][:limit]}


@app.get("/api/topics/{topic_id}")
def topic_detail(topic_id: int):
    d = data()
    if topic_id not in d["topics"]:
        raise HTTPException(404, "unknown topic")
    meta = d["topics"][topic_id]
    trend = next((t for t in d["trends"]["topics"] if t["topic_id"] == topic_id), None)
    series = d["daily"][d["daily"]["topic_id"] == topic_id].sort_values("day")
    posts = d["posts"][d["posts"]["topic_id"] == topic_id]
    reps = posts.set_index("post_id").reindex(meta["representative_post_ids"]).dropna(subset=["text"]).reset_index()
    recent = posts.sort_values("created_at", ascending=False).head(10)
    return {
        "topic": meta,
        "trend": trend,
        "daily": [{"day": str(r.day.date()), "posts": int(r.posts), "unique_authors": int(r.unique_authors),
                   **{p: int(getattr(r, p, 0)) for p in PLATFORMS}} for r in series.itertuples()],
        "representative_posts": [post_card(r) for r in reps.itertuples()],
        "recent_posts": [post_card(r) for r in recent.itertuples()],
        "related_topics": related_topics(d, topic_id, meta),
    }


# --------------------------------------------------------------------------- LLM (optional)
def llm_backend() -> str | None:
    """Which way to call Gemini, from the environment only:
      "vertex"  GOOGLE_CLOUD_PROJECT is set: Gemini on Vertex AI, authenticated with Application Default
                Credentials (on Cloud Run the attached service account, locally `gcloud auth application-default
                login`, optionally impersonating that account). No key anywhere.
      "apikey"  GEMINI_API_KEY is set: the Gemini Developer API (local development).
      None      neither: template answers, no network call."""
    if os.environ.get("GOOGLE_CLOUD_PROJECT"):
        return "vertex"
    if os.environ.get("GEMINI_API_KEY"):
        return "apikey"
    return None


def generate(prompt: str, model: str, backend: str) -> str:
    """One generateContent call; raises on any failure (the caller falls back to the template)."""
    # Same request body for both backends: the Gemini generateContent format (one user turn with one text part).
    body = {"contents": [{"role": "user", "parts": [{"text": prompt}]}]}
    if backend == "vertex":
        # Imported here, not at module level: only needed on this path, and the api tests never touch it.
        import google.auth
        from google.auth.transport.requests import AuthorizedSession

        project = os.environ["GOOGLE_CLOUD_PROJECT"]
        location = os.environ.get("GOOGLE_CLOUD_LOCATION", "global")  # where the model is served, not where
        # Cloud Run runs: the service can be in another region. Regional endpoints are <location>-aiplatform...;
        # the "global" location is the one exception with no prefix. Default "global": the current Gemini 3.x
        # models are only served there (Nov 2026: gemini-2.x and the regional endpoints return 404).
        host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
        url = (f"https://{host}/v1/projects/{project}/locations/{location}/publishers/google/models/"
               f"{model}:generateContent")
        # Application Default Credentials: on Cloud Run this is the service account attached to the service
        # (roles/aiplatform.user), locally whatever `gcloud auth application-default login` set up. There is no
        # key in the code, the config or the image. quota_project_id = the project billed for the call.
        creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"],
                                       quota_project_id=project)
        # AuthorizedSession adds (and refreshes) the OAuth bearer token on every request
        with AuthorizedSession(creds) as session:
            r = session.post(url, json=body, timeout=(10, 75))  # (connect, read) seconds; nginx allows 120 s
    else:
        # Gemini Developer API (local development only). The key is only read from the environment and sent as a
        # request header; it is never logged or returned.
        r = httpx.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                       headers={"x-goog-api-key": os.environ["GEMINI_API_KEY"]}, json=body, timeout=60)
    r.raise_for_status()  # 4xx / 5xx (quota, bad credentials, outage) -> exception -> template answer in explain()
    # response shape: candidates[0].content.parts[0].text; a KeyError here (e.g. a safety block with no
    # candidates) is also caught by the caller
    return r.json()["candidates"][0]["content"]["parts"][0]["text"]


# --------------------------------------------------------------------------- explanations: precomputed + cached
# Between two pipeline runs a topic's explanation cannot change: the trend numbers, the retrieved papers and so the
# prompt are the same. So it is generated once per snapshot instead of once per click:
#   1. precomputed  `python -m api.precompute` (api/precompute.py, run after trends + rag) writes
#                   explanations/<trends sid>/explanations.json for the top topics; the api reads it from the bucket.
#   2. live cache   a topic that was not precomputed is generated on its first request and kept in memory
#                   (per instance, lost when Cloud Run scales to zero).
# Both are tied to (trends snapshot, rag snapshot): a new run of either stage invalidates them.
EXPLAIN_STAGE = "explanations"
_PRECOMPUTED: dict = {"key": None, "doc": None, "checked": 0.0}
_LIVE_EXPLAIN: dict = {"key": None, "answers": {}}


def reset_explain_caches() -> None:
    _PRECOMPUTED.update(key=None, doc=None, checked=0.0)
    _LIVE_EXPLAIN.update(key=None, answers={})


def precomputed_explanations(trends_sid: str, rag_sid: str) -> dict | None:
    """explanations/<trends sid>/explanations.json, or None if it does not exist or was made for another rag
    snapshot (then its evidence is not what retrieval returns now). A missing file is looked for again at most
    once a minute: the precompute step finishes some minutes after trends/LATEST moves."""
    key, c = (trends_sid, rag_sid), _PRECOMPUTED
    if c["key"] == key and (c["doc"] is not None or time.time() - c["checked"] < 60):
        return c["doc"]
    rel = f"{EXPLAIN_STAGE}/{trends_sid}/explanations.json"
    try:
        remote.pull(rel)
    except Exception as e:  # noqa: BLE001 - bucket unreachable: answer live
        log.warning("could not pull %s (%s) -> explanations are generated live", rel, e)
    doc, path = None, DATA_ROOT / rel
    if path.exists():
        try:
            doc = json.loads(path.read_text())
        except ValueError as e:
            log.warning("%s is not valid JSON (%s) -> explanations are generated live", rel, e)
        if doc is not None and doc.get("rag_snapshot") != rag_sid:
            log.info("%s was made for rag snapshot %s, current is %s -> not used", rel, doc.get("rag_snapshot"), rag_sid)
            doc = None
        elif doc is not None:
            log.info("precomputed explanations for %s: %d topics", trends_sid, len(doc.get("topics", {})))
    c.update(key=key, doc=doc, checked=time.time())
    return doc


@app.get("/api/topics/{topic_id}/explain")
def explain(topic_id: int, k: int = 5):
    """Precomputed answer if there is one for this topic and k, else the cached live answer, else generate it now.
    `precomputed` and `generated_at` say which one the caller got."""
    d = data()
    if topic_id not in d["topics"]:
        raise HTTPException(404, "unknown topic")
    key = (latest("trends"), latest("rag"))
    doc = precomputed_explanations(*key)
    if doc and doc.get("k") == k and str(topic_id) in doc.get("topics", {}):
        return {**doc["topics"][str(topic_id)], "precomputed": True, "generated_at": doc.get("created_at")}
    if _LIVE_EXPLAIN["key"] != key:
        _LIVE_EXPLAIN.update(key=key, answers={})
    cached = _LIVE_EXPLAIN["answers"].get((topic_id, k))
    if cached:
        return cached
    out = {**explain_live(d, topic_id, k), "precomputed": False,
           "generated_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    if out.get("llm"):  # only a real LLM answer is kept: a template or an error is tried again next time
        _LIVE_EXPLAIN["answers"][(topic_id, k)] = out
    return out


def explain_live(d: dict, topic_id: int, k: int = 5) -> dict:
    """Retrieve the evidence and ask Gemini now (used by /explain for a topic that is not precomputed, and by
    api/precompute.py to build the precomputed file with exactly the same code)."""
    meta = d["topics"][topic_id]
    trend = next((t for t in d["trends"]["topics"] if t["topic_id"] == topic_id), {})
    # retrieval query built from the topic's top-5 c-TF-IDF keywords
    query = f"Why are researchers discussing {' '.join(meta['keywords'][:5])}?"
    # evidence = papers from the knowledge base (NeurIPS / ICML / ICLR), not the social posts
    evidence = retrieve(query, k=k)
    template = (f"Topic '{meta['label']}' has {trend.get('volume_7d', '?')} posts "
                f"in the last 7 days ({100 * trend.get('growth_wow', 0):+.0f}% week-over-week) from "
                f"{trend.get('unique_authors_7d', '?')} authors. "
                + ("See the retrieved evidence below." if evidence else
                   "No papers in the knowledge base yet (add files to data/kb/raw/)."))
    # Three outcomes for the explanation text, in this order:
    #   1. no LLM configured            -> template from the trend stats  (llm = None)
    #   2. LLM configured, no evidence  -> a note; the LLM is not called without papers to ground it on
    #   3. LLM configured + evidence    -> Gemini, or the template with `llm_error` if the call fails
    # The template is built first so that cases 1 and 3b share it.
    backend = llm_backend()
    # No LLM configured (docker compose without GOOGLE_CLOUD_PROJECT / GEMINI_API_KEY): a template answer from
    # the trend stats, no network call, "llm": None.
    if backend is None:
        return {"topic_id": topic_id, "query": query, "explanation": "[LLM not configured - placeholder] " + template,
                "llm": None, "evidence": evidence}
    # Retrieval always returns its k nearest papers, also for a topic the knowledge base does not cover (it holds
    # NeurIPS / ICML / ICLR papers only). First real run (2026-12-02): topic "wireless / channel / csi" got papers
    # about spatial-frequency channels in vision models (similarity 0.24-0.28) and the LLM wrote a fluent answer
    # about the wrong subject; "trump signs / executive order" and "ai bubble" have no paper at all. When the best
    # paper is below `explanations.min_similarity` (or there is none), the explanation is grounded on the topic's
    # own posts instead (explain_from_posts): what is being discussed, with the posts as the evidence.
    best = max((float(e.get("similarity", 1.0)) for e in evidence), default=None)
    min_sim = float((load_config().get("explanations") or {}).get("min_similarity", 0.4))
    if best is None or best < min_sim:
        return explain_from_posts(d, topic_id, meta, trend, query, k, backend, template, best)
    prompt = (
        # grounding: the model may only use the retrieved papers and must cite them as [n] (numbered like `evidence`)
        "You explain emerging AI/ML research trends. Using ONLY the evidence papers, write 3-4 sentences: "
        "what the topic is and why activity around it is rising. Cite papers as [1], [2].\n\n"
        f"Topic keywords: {', '.join(meta['keywords'])}\nTrend stats: {json.dumps({k: trend.get(k) for k in ('volume_7d', 'growth_wow', 'unique_authors_7d', 'cross_platform')})}\n\n"
        + "\n".join(f"[{i + 1}] ({e['platform']} {e['community']} {e['day']}) {e['text']}" for i, e in enumerate(evidence))
    )
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
    try:
        text = generate(prompt, model, backend)
    except Exception as e:  # noqa: BLE001 - an LLM failure must not break the page: fall back to the template
        # Before MS3 this surfaced as a 500 and the app showed "explanation unavailable". Now the page still
        # renders: template text, the retrieved papers, and llm_error so the frontend / logs can tell why.
        # The exception text may contain the request URL; only the type is returned, the details go to the log.
        log.warning("LLM explanation failed (%s: %s) -> template answer", type(e).__name__, e)
        return {"topic_id": topic_id, "query": query, "explanation": "[LLM unavailable - placeholder] " + template,
                "llm": None, "llm_error": type(e).__name__, "evidence": evidence}
    return {"topic_id": topic_id, "query": query, "explanation": text, "llm": model, "evidence": evidence,
            "evidence_type": "papers"}


def topic_posts_for_explanation(d: dict, topic_id: int, k: int, recent_days: int = 90) -> list[dict]:
    """Up to k posts of the topic itself to ground an explanation on: first the most upvoted discussion posts (HN,
    Hugging Face articles) of the last `recent_days` days of data, then the newest papers of the topic. Cards have
    the same fields as every post in the api (post_card)."""
    posts = d["posts"][d["posts"]["topic_id"] == topic_id]
    if posts.empty:
        return []
    recent = posts[posts["created_at"] > posts["created_at"].max() - pd.Timedelta(days=recent_days)]
    talk = recent[recent["platform"].isin(("hn", "hf_article"))].sort_values("score", ascending=False).head(k)
    rest = posts[~posts["post_id"].isin(talk["post_id"])].sort_values("created_at", ascending=False).head(k - len(talk))
    return [post_card(r) for r in pd.concat([talk, rest]).itertuples()]


def explain_from_posts(d: dict, topic_id: int, meta: dict, trend: dict, query: str, k: int, backend: str,
                       template: str, best: float | None) -> dict:
    """The explanation for a topic the paper knowledge base does not cover: what the topic's own posts are about.
    `evidence` is then those posts (`evidence_type: "topic_posts"`), and `low_similarity` says how far the best
    paper was (None = the knowledge base returned nothing). HN posts are titles only, so the prompt asks for what
    is being discussed, not for details the titles do not contain."""
    out = {"topic_id": topic_id, "query": query, "evidence_type": "topic_posts",
           "low_similarity": None if best is None else round(best, 4)}
    cards = topic_posts_for_explanation(d, topic_id, k)
    if not cards:
        return {**out, "llm": None, "evidence": [],
                "explanation": "No papers in the knowledge base yet (add files to data/kb/raw/) and no posts for "
                               "this topic, so there is no evidence to ground an explanation."}
    prompt = (
        "You explain what an online AI/ML community is discussing. Using ONLY the posts below (Hacker News story "
        "titles with their points, Hugging Face articles, arXiv papers of one topic), write 3-4 sentences: what "
        "the topic is about and why it is getting attention now. Do not add facts that are not in the posts. "
        "Cite posts as [1], [2].\n\n"
        f"Topic keywords: {', '.join(meta['keywords'])}\nTrend stats: {json.dumps({x: trend.get(x) for x in ('volume_7d', 'growth_wow', 'unique_authors_7d', 'cross_platform')})}\n\n"
        + "\n".join(f"[{i + 1}] ({c['platform']} {c['created_at'][:10]}, {c['score']} points) {c['text'][:300]}"
                    for i, c in enumerate(cards))
    )
    model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")
    try:
        text = generate(prompt, model, backend)
    except Exception as e:  # noqa: BLE001 - same policy as the paper path: the page still renders
        log.warning("LLM explanation from posts failed (%s: %s) -> template answer", type(e).__name__, e)
        return {**out, "explanation": "[LLM unavailable - placeholder] " + template, "llm": None,
                "llm_error": type(e).__name__, "evidence": cards}
    return {**out, "explanation": text, "llm": model, "evidence": cards}


@app.get("/api/search")
def search(q: str = Query(..., min_length=3), k: int = Query(5, ge=1, le=20)):
    return {"query": q, "results": retrieve(q, k)}


@app.get("/api/watchlist")
def get_watchlist():
    return {"topic_ids": sorted(WATCHLIST)}


def watchlist_writable() -> bool:
    """Writes to the watchlist are allowed only when WATCHLIST_WRITE=true (docker-compose / local demo).

    On the public Cloud Run URL anyone could otherwise POST / DELETE; the watchlist is one in-memory set shared by
    every visitor (and per instance), so it must stay read-only there until per-user storage exists (MS4)."""
    return os.environ.get("WATCHLIST_WRITE", "").lower() in ("1", "true", "yes")


def require_watchlist_write() -> None:
    if not watchlist_writable():
        raise HTTPException(403, "watchlist is read-only on this deployment (set WATCHLIST_WRITE=true to enable)")


@app.post("/api/watchlist/{topic_id}")
def add_watch(topic_id: int):
    require_watchlist_write()
    WATCHLIST.add(topic_id)
    return get_watchlist()


@app.delete("/api/watchlist/{topic_id}")
def remove_watch(topic_id: int):
    require_watchlist_write()
    WATCHLIST.discard(topic_id)
    return get_watchlist()


# --------------------------------------------------------------------------- MS4: post search, assistant, warm-up
# Routers of the MS4 modules. Included at the end: they read latest() / _load() / post_card() / retrieve() from
# this module at call time.
from api.post_search import router as post_search_router  # noqa: E402

app.include_router(post_search_router)
from api import warmup  # noqa: E402
from api.chat import router as chat_router  # noqa: E402

app.include_router(chat_router)  # POST /api/chat: the assistant (api/chat.py)
from api.hot import router as hot_router  # noqa: E402

app.include_router(hot_router)  # GET /api/hot, /api/hot/hf-trending: the lists beside the cards (api/hot.py)
app.include_router(warmup.router)  # GET /api/warmup: warm-up progress
# the first request starts the warm-up; requests wait for the data they need instead of loading it twice
app.middleware("http")(warmup.wait_until_ready)

# POST /mcp: the same read-only tools as a remote MCP server for Claude and other MCP clients (api/mcp_server.py).
# Its route is added to this app (not mounted under a prefix, which would redirect /mcp to /mcp/), and its session
# manager runs in the app's lifespan.
from api import mcp_server  # noqa: E402

app.router.routes.extend(mcp_server.http_app.routes)
app.router.lifespan_context = mcp_server.lifespan


def main() -> None:
    import uvicorn

    uvicorn.run("api.main:app", host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))


if __name__ == "__main__":
    main()
