"""Warm-up at start-up: load the snapshot before users need it, and download it faster (MS4, cold starts).

A new api instance (Cloud Run scales to zero) used to load everything lazily, one piece per first request:
/api/trends downloaded the warehouse, the first /explain the Chroma index, the first Explore search the post
embeddings - serially, file by file. Now, when the server starts:

  1. data    trends / topics / warehouse files, downloaded in parallel, then _load()          (needed by every page)
  2. rag     the embedded Chroma index of the latest rag snapshot, then _retriever() + its query encoder (explain)
     posts   topics/<sid>/embeddings.npy, then the post-search index + the query embedder      (Explore, chat)
     (2a and 2b run in parallel threads after step 1)

Large objects (the warehouse, embeddings.npy) are downloaded in 32 MB chunks by several threads
(google-cloud-storage transfer_manager), small ones by a thread pool. The files land in DATA_ROOT where
remote.pull() finds them up to date (same MD5) and skips them.

When: the first HTTP request an instance receives starts the warm-up (on Cloud Run that is the request that
caused the cold start, so nothing is lost by not using a start-up hook, which newer FastAPI versions dropped in
favour of lifespan). It runs in a background thread.

Requests that arrive during the warm-up wait for the step they need (wait_until_ready middleware) instead of
loading the same data a second time in parallel, which would double the memory peak. /health never waits, so
Cloud Run's probes and the frontend's snapshot label answer at once. GET /api/warmup shows the progress.

WARMUP=1 / 0 forces it on / off. The default ("auto") warms up only when DATA_BUCKET is set, i.e. when there is
something to download (Cloud Run, docker compose with the bucket); the api tests and the e2e stack run without a
bucket, so for them everything stays lazy as before.
"""

from __future__ import annotations

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter

router = APIRouter()

STEPS = ("data", "rag", "posts")
EVENTS = {k: threading.Event() for k in STEPS}
STATUS: dict = {"started": False, "finished": False, "steps": {}, "seconds": {}, "files_downloaded": 0}
WAIT_TIMEOUT = float(os.environ.get("WARMUP_WAIT_SECONDS", "240"))
BIG_FILE = 64 * 2**20  # objects at least this large are downloaded in parallel chunks
CHUNK = 32 * 2**20


def _m():
    from api import main as m

    return m


def needs(path: str) -> tuple[str, ...]:
    """Which warm-up steps a request path depends on."""
    if not path.startswith("/api/") or path == "/api/warmup":
        return ()
    if path.startswith("/api/chat"):
        return ("data", "posts", "rag")
    if path.startswith("/api/posts/search"):
        return ("data", "posts")
    if path.startswith("/api/search") or path.endswith("/explain"):
        return ("data", "rag")
    return ("data",)


def reset() -> None:
    for e in EVENTS.values():
        e.clear()
    STATUS.update({"started": False, "finished": False, "steps": {}, "seconds": {}, "files_downloaded": 0})


# --------------------------------------------------------------------------- faster downloads
def _download(store, name: str, dest) -> None:
    bucket = getattr(store, "bucket", None)  # only the GCS store has one (the file:// test store has not)
    if bucket is not None:
        try:
            blob = bucket.get_blob(store._name(name))
            if blob is not None and (blob.size or 0) >= BIG_FILE:
                from google.cloud.storage import transfer_manager

                transfer_manager.download_chunks_concurrently(blob, str(dest), chunk_size=CHUNK, max_workers=8,
                                                              worker_type=transfer_manager.THREAD)
                return
        except Exception as e:  # noqa: BLE001 - older library / no permission for get_blob: plain download
            _m().log.warning("chunked download of %s failed (%s) -> plain download", name, e)
    store.download(name, dest)


def prefetch(rels: list[str], workers: int = 8) -> int:
    """Download the objects under `rels` that are missing or changed locally, in parallel. Returns the count."""
    m = _m()
    r = m.remote
    if not r.enabled():
        return 0
    store, root, todo = r._store(), m.DATA_ROOT, []
    for rel in rels:
        try:
            listing = store.list(rel.strip("/"))
        except Exception as e:  # noqa: BLE001 - a missing optional file must not stop the warm-up
            m.log.warning("warm-up: cannot list %s (%s)", rel, e)
            continue
        for name, md5 in listing.items():
            dest = root / name
            if not (dest.is_file() and r.md5_b64(dest) == md5):
                todo.append((name, dest))

    def get(item):
        name, dest = item
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        _download(store, name, tmp)
        tmp.replace(dest)  # a reader never sees a half-written file

    with ThreadPoolExecutor(max_workers=workers) as ex:
        list(ex.map(get, todo))
    STATUS["files_downloaded"] += len(todo)
    return len(todo)


# --------------------------------------------------------------------------- the warm-up itself
def _step(name: str, fn) -> None:
    t0 = time.perf_counter()
    try:
        fn()
        STATUS["steps"][name] = "ok"
    except Exception as e:  # noqa: BLE001 - requests then load lazily and report the real error themselves
        STATUS["steps"][name] = f"error: {type(e).__name__}"
        _m().log.warning("warm-up step %s failed: %s: %s", name, type(e).__name__, e)
    finally:
        STATUS["seconds"][name] = round(time.perf_counter() - t0, 2)
        EVENTS[name].set()


def warm() -> None:
    m = _m()
    from api import post_search as ps

    t0 = time.perf_counter()
    try:
        sid = m.latest("trends")
    except Exception as e:  # noqa: BLE001 - no data yet (fresh stack): nothing to warm
        for k in STEPS:
            STATUS["steps"][k] = f"skipped: {type(e).__name__}"
            EVENTS[k].set()
        STATUS["finished"] = True
        return

    def data():
        prefetch([*(f"trends/{sid}/{f}" for f in ("trends.json", "topic_daily.parquet", "related.json", "manifest.json")),
                  *(f"topics/{sid}/{f}" for f in ("topics.json", "doc_topics.parquet", "manifest.json")),
                  "warehouse/posts.parquet"])
        m._load(sid)

    def rag():
        rsid = m.latest("rag")
        prefetch([f"rag/{rsid}/manifest.json", f"rag/{rsid}/embedder.joblib", f"rag/{rsid}/chroma"])
        r = m._retriever(rsid)
        if r is not None:
            r[0].embed(["warm up"])  # loads the index's query encoder (ONNX) once: the first /explain is fast

    def posts():
        prefetch([f"topics/{sid}/embeddings.npy", f"topics/{sid}/embedder.joblib"])
        idx = ps._index(str(m.DATA_ROOT), sid)
        if idx["vecs"] is not None:
            ps.query_vector(idx, sid, "warm up")  # loads the ONNX model once, so the first search is fast

    _step("data", data)
    threads = [threading.Thread(target=_step, args=(k, f), daemon=True) for k, f in (("rag", rag), ("posts", posts))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    STATUS["finished"] = True
    STATUS["seconds"]["total"] = round(time.perf_counter() - t0, 2)
    m.log.info("warm-up done in %.1f s: %s", STATUS["seconds"]["total"], STATUS["steps"])


def enabled() -> bool:
    v = os.environ.get("WARMUP", "auto").lower()
    if v in ("0", "false", "no"):
        return False
    return v in ("1", "true", "yes") or bool(os.environ.get("DATA_BUCKET", "").strip())


_START_LOCK = threading.Lock()


def start() -> None:
    """Run warm() once per process in a background thread (the server keeps answering meanwhile)."""
    with _START_LOCK:
        if STATUS["started"]:
            return
        reset()
        STATUS["started"] = True
        threading.Thread(target=warm, name="warmup", daemon=True).start()


async def wait_until_ready(request, call_next):
    """HTTP middleware: the first request starts the warm-up; a request is held until the steps it depends on are
    done (at most WAIT_TIMEOUT). /health and /api/warmup never wait."""
    if not STATUS["started"] and enabled():
        start()
    if STATUS["started"]:
        pending = [EVENTS[k] for k in needs(request.url.path) if not EVENTS[k].is_set()]
        if pending:
            t0 = time.perf_counter()
            for ev in pending:
                await asyncio.to_thread(ev.wait, WAIT_TIMEOUT)
            _m().log.info("%s waited %.1f s for the warm-up", request.url.path, time.perf_counter() - t0)
    return await call_next(request)


@router.get("/api/warmup")
def warmup_status():
    """Progress of the start-up warm-up (smoke tests, debugging cold starts)."""
    return {**STATUS, "ready": {k: e.is_set() for k, e in EVENTS.items()}}
