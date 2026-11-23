"""Tests of the start-up warm-up (api/warmup.py): which requests wait for what, parallel prefetch from a
stand-in bucket, the warm-up steps on the tiny snapshot, and failure handling."""
import threading
import time

import pytest

from api import post_search as ps
from api import warmup


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    monkeypatch.delenv("WARMUP", raising=False)
    warmup.reset()
    ps._index.cache_clear()
    yield
    warmup.reset()
    ps._index.cache_clear()


@pytest.mark.parametrize("path,steps", [
    ("/health", ()), ("/docs", ()), ("/api/warmup", ()),
    ("/api/trends", ("data",)), ("/api/topics/3", ("data",)), ("/api/meta", ("data",)),
    ("/api/topics/3/explain", ("data", "rag")), ("/api/search", ("data", "rag")),
    ("/api/posts/search", ("data", "posts")), ("/api/chat", ("data", "posts", "rag")),
])
def test_needs(path, steps):
    assert warmup.needs(path) == steps


@pytest.mark.parametrize("env,bucket,on", [
    (None, "", False), (None, "gs://b/data", True), ("0", "gs://b/data", False), ("1", "", True), ("false", "", False),
])
def test_enabled(monkeypatch, env, bucket, on):
    if env is not None:
        monkeypatch.setenv("WARMUP", env)
    monkeypatch.setenv("DATA_BUCKET", bucket)
    assert warmup.enabled() is on


# --------------------------------------------------------------------------- prefetch
class FakeRemote:
    """remote module stand-in: a dict bucket {name: bytes}; md5 = the bytes themselves (enough for change detection)."""

    def __init__(self, objects):
        self.objects, self.downloads = objects, []
        store = self

        class Store:
            def list(self, rel):
                if rel == "broken":
                    raise OSError("no access")
                return {n: b for n, b in store.objects.items() if n == rel or n.startswith(rel + "/")}

            def download(self, name, dest):
                time.sleep(0.05)
                store.downloads.append(name)
                dest.write_bytes(store.objects[name])

        self._s = Store()

    def enabled(self):
        return True

    def _store(self):
        return self._s

    @staticmethod
    def md5_b64(path):
        return path.read_bytes()


def test_prefetch_downloads_missing_and_changed_files_in_parallel(monkeypatch, tmp_path):
    import api.main as api_main

    objs = {f"rag/s/chroma/f{i}": f"v{i}".encode() for i in range(8)}
    objs["warehouse/posts.parquet"] = b"new"
    fake = FakeRemote(objs)
    monkeypatch.setattr(api_main, "remote", fake)
    monkeypatch.setattr(api_main, "DATA_ROOT", tmp_path)
    (tmp_path / "rag/s/chroma").mkdir(parents=True)
    (tmp_path / "rag/s/chroma/f0").write_bytes(b"v0")  # up to date -> skipped
    (tmp_path / "warehouse").mkdir()
    (tmp_path / "warehouse/posts.parquet").write_bytes(b"old")  # changed -> downloaded

    t0 = time.perf_counter()
    n = warmup.prefetch(["rag/s/chroma", "warehouse/posts.parquet", "broken", "missing"], workers=8)
    assert n == 8 and sorted(fake.downloads) == sorted([*(f"rag/s/chroma/f{i}" for i in range(1, 8)),
                                                       "warehouse/posts.parquet"])
    assert time.perf_counter() - t0 < 0.3  # 8 x 50 ms in parallel, not 400 ms in a row
    assert (tmp_path / "warehouse/posts.parquet").read_bytes() == b"new"
    assert not list(tmp_path.rglob("*.part"))
    assert warmup.STATUS["files_downloaded"] == 8


def test_prefetch_without_bucket_does_nothing(client):
    assert warmup.prefetch(["warehouse/posts.parquet"]) == 0


# --------------------------------------------------------------------------- warm()
@pytest.mark.integration
def test_warm_loads_every_step_on_the_snapshot(client):
    import api.main as api_main

    warmup.warm()
    assert warmup.STATUS["finished"] is True
    assert warmup.STATUS["steps"]["data"] == "ok" and warmup.STATUS["steps"]["posts"] == "ok"
    assert all(e.is_set() for e in warmup.EVENTS.values())
    assert api_main._load.cache_info().currsize == 1 and ps._index.cache_info().currsize == 1


@pytest.mark.integration
def test_failed_step_does_not_block_requests(client, monkeypatch):
    import api.main as api_main

    monkeypatch.setattr(api_main, "_retriever", lambda sid: (_ for _ in ()).throw(RuntimeError("chroma broken")))
    warmup.warm()
    assert warmup.STATUS["steps"]["rag"] == "error: RuntimeError"
    assert warmup.EVENTS["rag"].is_set()


def test_warm_without_data_is_skipped(empty_client):
    warmup.warm()
    assert all(v.startswith("skipped") for v in warmup.STATUS["steps"].values())
    assert all(e.is_set() for e in warmup.EVENTS.values())


# --------------------------------------------------------------------------- middleware + status endpoint
@pytest.mark.system
def test_requests_wait_for_their_step_and_health_does_not(client):
    warmup.STATUS["started"] = True  # as if a warm-up were running: nothing is ready yet

    def finish_later():
        time.sleep(0.4)
        warmup.EVENTS["data"].set()

    threading.Thread(target=finish_later).start()
    t0 = time.perf_counter()
    assert client.get("/health").status_code == 200
    assert time.perf_counter() - t0 < 0.3
    assert client.get("/api/warmup").json()["ready"] == {"data": False, "rag": False, "posts": False}
    r = client.get("/api/trends")
    assert r.status_code == 200 and time.perf_counter() - t0 >= 0.4


@pytest.mark.system
def test_first_request_starts_the_warm_up(client, monkeypatch):
    monkeypatch.setenv("WARMUP", "1")
    assert client.get("/health").status_code == 200
    for _ in range(100):
        if warmup.STATUS["finished"]:
            break
        time.sleep(0.05)
    status = client.get("/api/warmup").json()
    assert status["started"] and status["finished"] and status["ready"]["data"]
    assert client.get("/api/posts/search", params={"q": "VLM"}).json()["matches"]["total"] == 2
