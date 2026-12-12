# Tests the FastAPI backend (api.main) through HTTP with FastAPI's TestClient: no uvicorn, no Docker network.
# The `client` fixture (conftest.py) writes a tiny but complete snapshot (topics, trends, warehouse, empty rag)
# into tmp_path and points the app at it, so nothing is downloaded: no bucket, no ChromaDB, no Gemini call.
# Run only this file: just test -k test_api   (no Docker: just test-local -k test_api)
"""REST API of the app: smoke checks, endpoint behaviour, and one full user flow (system test)."""
import httpx
import pytest

import api.main as api_main


# ------------------------------------------------------------------ smoke: starts and answers
@pytest.mark.smoke
def test_health_without_data_still_answers(empty_client):
    r = empty_client.get("/health")
    assert r.status_code == 200 and r.json() == {"status": "ok", "trends_snapshot": None, "watchlist_writable": True}


@pytest.mark.smoke
@pytest.mark.parametrize("path", ["/api/trends", "/api/topics/0", "/api/topics/0/explain"])
def test_data_endpoints_return_503_before_the_pipeline_ran(empty_client, path):
    # a clear "run the pipeline first" error, not a 500 stack trace
    r = empty_client.get(path)
    assert r.status_code == 503 and "run the pipeline" in r.json()["detail"]


@pytest.mark.smoke
def test_health_reports_the_loaded_snapshot(client):
    from conftest import SID

    assert client.get("/health").json() == {"status": "ok", "trends_snapshot": SID, "watchlist_writable": True}


# ------------------------------------------------------------------ endpoint behaviour
@pytest.mark.parametrize("limit, expected_ids", [(1, [1]), (2, [1, 0]), (10, [1, 0, 2])])
def test_trends_keep_the_lstm_ranking_and_respect_limit(client, limit, expected_ids):
    body = client.get("/api/trends", params={"limit": limit}).json()
    assert body["ranked_by"] == "lstm"
    assert [t["topic_id"] for t in body["topics"]] == expected_ids


@pytest.mark.parametrize("limit", [0, 101, "abc"])
def test_trends_reject_invalid_limit(client, limit):
    assert client.get("/api/trends", params={"limit": limit}).status_code == 422


@pytest.mark.parametrize("path", ["/api/topics/999", "/api/topics/999/explain"])
def test_unknown_topic_is_404(client, path):
    assert client.get(path).status_code == 404


def test_topic_detail_series_posts_and_related(client):
    body = client.get("/api/topics/1").json()
    assert body["topic"]["label"] == "small vision language models"
    assert body["trend"]["p_grow"] == 0.81
    # growth curve: one row per day, sorted, with per-source counts
    assert [d["day"] for d in body["daily"]] == ["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04"]
    assert set(body["daily"][0]) == {"day", "posts", "unique_authors", "hn", "arxiv", "hf"}
    # posts: only this topic's posts, newest first; hn:99 (not assigned by the topic model) never appears
    assert [p["post_id"] for p in body["recent_posts"]] == ["hn:2", "hn:1"]
    assert [p["post_id"] for p in body["representative_posts"]] == ["hn:1"]
    # related topics share keywords ('language') and never include the topic itself or the outlier topic -1
    assert [t["topic_id"] for t in body["related_topics"]] == [0]


def test_missing_representative_post_is_skipped(client):
    # topic 0 lists hn:404, which is not in the warehouse: it is dropped instead of crashing the page
    body = client.get("/api/topics/0").json()
    assert [p["post_id"] for p in body["representative_posts"]] == ["arxiv:1"]


def test_explain_without_llm_key_and_empty_knowledge_base(client):
    body = client.get("/api/topics/1/explain").json()
    assert body["llm"] is None and body["evidence"] == []
    assert body["query"] == "Why are researchers discussing vlm vision language edge?"
    assert "placeholder" in body["explanation"] and "+50% week-over-week" in body["explanation"]
    assert "No papers in the knowledge base yet" in body["explanation"]


def test_explain_with_key_calls_gemini_with_grounded_prompt(client, monkeypatch):
    evidence = [{"similarity": 0.9, "text": "A small VLM for phones", "platform": "kb", "community": "NeurIPS",
                 "day": "2025-12-01", "url": "https://example.org/p"}]
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: evidence)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    sent = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "Edge VLMs are rising [1]."}]}}]}

    def fake_post(url, headers, json, timeout):
        sent.update(url=url, headers=headers, prompt=json["contents"][0]["parts"][0]["text"])
        return FakeResponse()

    monkeypatch.setattr(api_main.httpx, "post", fake_post)
    body = client.get("/api/topics/1/explain").json()
    assert body["explanation"] == "Edge VLMs are rising [1]." and body["llm"] == "gemini-3.5-flash"
    assert "[1] (kb NeurIPS 2025-12-01) A small VLM for phones" in sent["prompt"]  # evidence is numbered
    assert "test-key-not-real" not in str(body)  # the key is never echoed back


# Regression for the MS2 review finding "a Gemini error returns 500": on Cloud Run an LLM outage, quota error or
# bad credentials must not break the topic page. Expected: HTTP 200, the template text, llm=None, llm_error set,
# and the retrieved papers still returned so the page can show the evidence.
def test_explain_falls_back_to_template_when_gemini_fails(client, monkeypatch):
    evidence = [{"similarity": 0.9, "text": "A small VLM for phones", "platform": "kb", "community": "NeurIPS",
                 "day": "2025-12-01", "url": "https://example.org/p"}]
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: evidence)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")

    def failing_post(*a, **kw):  # stands in for httpx.post: the Gemini Developer API answering 429
        raise httpx.HTTPStatusError("429 quota", request=None, response=None)

    monkeypatch.setattr(api_main.httpx, "post", failing_post)  # no real network call in tests
    r = client.get("/api/topics/1/explain")
    assert r.status_code == 200
    body = r.json()
    assert body["llm"] is None and body["llm_error"] == "HTTPStatusError"
    assert "placeholder" in body["explanation"] and "+50% week-over-week" in body["explanation"]
    assert body["evidence"] == evidence  # the retrieved papers are still returned


# Backend selection: GOOGLE_CLOUD_PROJECT set -> Gemini on Vertex AI through ADC (the Cloud Run service account),
# no API key needed, and the key path must not be touched. generate() itself is replaced, so this test checks the
# routing and the grounded prompt, not the HTTP call (that is the next test).
def test_explain_prefers_vertex_when_project_is_set(client, monkeypatch):
    evidence = [{"similarity": 0.9, "text": "A small VLM for phones", "platform": "kb", "community": "NeurIPS",
                 "day": "2025-12-01", "url": "https://example.org/p"}]
    monkeypatch.setattr(api_main, "retrieve", lambda q, k=5, topic_id=None: evidence)
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "global")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(api_main.httpx, "post", lambda *a, **kw: pytest.fail("the API-key path must not be used"))
    seen = {}

    def fake_generate(prompt, model, backend):  # records what explain() asked for and returns a canned answer
        seen.update(backend=backend, model=model, prompt=prompt)
        return "Edge VLMs are rising [1]."

    monkeypatch.setattr(api_main, "generate", fake_generate)
    body = client.get("/api/topics/1/explain").json()
    assert seen["backend"] == "vertex" and seen["model"] == "gemini-3.5-flash"
    assert "[1] (kb NeurIPS 2025-12-01) A small VLM for phones" in seen["prompt"]
    assert body["explanation"] == "Edge VLMs are rising [1]." and body["llm"] == "gemini-3.5-flash"


# Unit test of generate() on the Vertex path: credentials come from google.auth.default() (ADC), the request goes
# to the regional endpoint <location>-aiplatform.googleapis.com, and the body is the Gemini generateContent format.
# google.auth and AuthorizedSession are replaced by fakes, so no credentials and no network are needed.
def test_vertex_generate_uses_adc_and_regional_endpoint(monkeypatch):
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "europe-west1")
    # ADC stand-in: returns (credentials, project) like the real call; a plain object is enough for the fake session
    monkeypatch.setattr(google.auth, "default", lambda scopes, quota_project_id: (object(), "test-project"))
    seen = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    class FakeSession:  # AuthorizedSession stand-in: context manager with a post() that records the request
        def __init__(self, creds):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def post(self, url, json, timeout):
            seen.update(url=url, body=json)
            return FakeResponse()

    monkeypatch.setattr("google.auth.transport.requests.AuthorizedSession", FakeSession)
    assert api_main.generate("hello", "gemini-2.5-flash", "vertex") == "ok"
    assert seen["url"] == ("https://europe-west1-aiplatform.googleapis.com/v1/projects/test-project/locations/"
                           "europe-west1/publishers/google/models/gemini-2.5-flash:generateContent")
    assert seen["body"]["contents"][0]["parts"][0]["text"] == "hello"


# The "global" location (the default, where Gemini 3.x is served) has no region prefix in the host name.
def test_vertex_generate_global_location_has_no_host_prefix(monkeypatch):
    import google.auth

    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    monkeypatch.delenv("GOOGLE_CLOUD_LOCATION", raising=False)  # default -> global
    monkeypatch.setattr(google.auth, "default", lambda scopes, quota_project_id: (object(), "test-project"))
    seen = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}

    class FakeSession:
        def __init__(self, creds):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def post(self, url, json, timeout):
            seen["url"] = url
            return FakeResponse()

    monkeypatch.setattr("google.auth.transport.requests.AuthorizedSession", FakeSession)
    assert api_main.generate("hello", "gemini-3.5-flash", "vertex") == "ok"
    assert seen["url"] == ("https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/"
                           "publishers/google/models/gemini-3.5-flash:generateContent")


def test_explain_with_key_but_no_papers_uses_the_topic_posts(client, monkeypatch):
    # MS5: an empty (or unrelated) knowledge base no longer ends in "no evidence": the explanation is grounded on
    # the topic's own posts, most upvoted discussion post first, and says so (evidence_type).
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    sent = {}
    monkeypatch.setattr(api_main, "generate", lambda prompt, model, backend: sent.update(prompt=prompt) or "VLMs [1].")
    body = client.get("/api/topics/1/explain").json()
    assert body["llm"] == "gemini-3.5-flash" and body["evidence_type"] == "topic_posts"
    assert [e["post_id"] for e in body["evidence"]] == ["hn:1", "hn:2"] and body["low_similarity"] is None
    assert "[1] (hn 2026-10-03, 120 points) Show HN: tiny VLM on a phone" in sent["prompt"]


# Cloud Run path of _retriever(): CHROMA_HOST unset -> the api opens the file-based index rag/<sid>/chroma/ that the
# rag stage exports (rag.main.export_embedded). The test writes such an index itself with chromadb.PersistentClient
# (2-d vectors, no embedding model) and fakes the query embedder, so no server, no model download, no bucket.
@pytest.mark.integration
def test_search_reads_embedded_index_without_chroma_server(client, snapshot, monkeypatch):
    import json

    import chromadb
    import numpy as np

    from conftest import RAG_SID

    rag_dir = snapshot / "rag" / RAG_SID
    col = chromadb.PersistentClient(path=str(rag_dir / "chroma")).create_collection(
        "papers_test", embedding_function=None, metadata={"hnsw:space": "cosine"})
    col.add(ids=["a", "b"], embeddings=[[1.0, 0.0], [0.0, 1.0]], documents=["VLMs on phones", "protein folding"],
            metadatas=[{"platform": "kb", "community": "NeurIPS", "day": "2025-12-01", "url": "u1", "title": "t1",
                        "post_id": "p1", "venue": "NeurIPS", "year": 2025},
                       {"platform": "kb", "community": "ICML", "day": "2025-06-01", "url": "u2", "title": "t2",
                        "post_id": "p2", "venue": "ICML", "year": 2025}])
    # the manifest the real rag stage writes: collection name + which folder holds the embedded copy
    (rag_dir / "manifest.json").write_text(json.dumps(
        {"params": {"collection_name": "papers_test", "embedding_backend": "fastembed",
                    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"},
         "metrics": {"embedded_dir": "chroma"}}))
    (rag_dir / "embedder.joblib").write_bytes(b"")  # exists so remote.pull / emb.load have a file; unused by the fake

    class FakeEmbedder:  # the query embedding is a 2-d unit vector pointing at document "a"
        def __init__(self, *a, **kw):
            pass

        def load(self, path):
            pass

        def embed(self, texts):
            return np.array([[1.0, 0.0]] * len(texts), dtype="float32")

    monkeypatch.setattr(api_main, "Embedder", FakeEmbedder)
    monkeypatch.delenv("CHROMA_HOST", raising=False)  # = Cloud Run: no Chroma server
    api_main._retriever.cache_clear()  # the fixture's empty-KB retriever (None) must not be reused
    body = client.get("/api/search", params={"q": "vlm on phones", "k": 1}).json()
    assert [r["text"] for r in body["results"]] == ["VLMs on phones"]
    assert body["results"][0]["similarity"] > 0.99 and body["results"][0]["community"] == "NeurIPS"


# A rag snapshot made before the export existed has a collection name but no chroma/ folder. Without a Chroma
# server the api cannot serve it: it must answer a 503 with a message that says what to do, not crash in chromadb.
def test_search_is_503_when_rag_snapshot_has_no_embedded_index(client, snapshot, monkeypatch):
    import json

    from conftest import RAG_SID

    (snapshot / "rag" / RAG_SID / "manifest.json").write_text(json.dumps(
        {"params": {"collection_name": "papers_old", "embedding_backend": "fastembed",
                    "embedding_model": "sentence-transformers/all-MiniLM-L6-v2"}, "metrics": {}}))
    (snapshot / "rag" / RAG_SID / "embedder.joblib").write_bytes(b"")
    monkeypatch.setattr(api_main, "Embedder", lambda *a, **kw: type("E", (), {"load": lambda s, p: None})())
    monkeypatch.delenv("CHROMA_HOST", raising=False)
    api_main._retriever.cache_clear()
    r = client.get("/api/search", params={"q": "anything"})
    assert r.status_code == 503 and "no embedded index" in r.json()["detail"]



# MS5: the query encoder comes from the rag manifest (the model that built the index), not from the api's config,
# so the api switches encoder together with rag/LATEST: an index built before MS5 keeps the base model, a new one
# gets the fine-tuned export, and an export whose bytes differ from the indexed one is refused.
FT = "models/embedding/20261023T064636Z-158194/onnx"
BASE = "sentence-transformers/all-MiniLM-L6-v2"


def _rag_manifest(model=None, sha=None, backend="fastembed"):
    params = {"collection_name": "papers_test"}
    if model:
        params.update(embedding_backend=backend, embedding_model=model, embedding_model_sha256=sha)
    return {"params": params, "metrics": {"embedded_dir": "chroma"}}


def test_query_encoder_follows_the_rag_manifest_not_the_config(monkeypatch):
    monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)
    monkeypatch.setattr(api_main, "load_config", lambda: {"rag": {"embedding_backend": "fastembed",
                                                                  "embedding_model": FT}})
    # old index (base model) while the config already names the fine-tuned model: the base model it is
    assert api_main.query_encoder(_rag_manifest(BASE)).model_name == BASE
    # a manifest that names no model (written before the field existed): the config
    assert api_main.query_encoder(_rag_manifest()).model_name == FT


@pytest.mark.integration
def test_query_encoder_checks_the_baked_model_against_the_index(tmp_path, monkeypatch):
    import hashlib

    from fastapi import HTTPException

    monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)
    monkeypatch.delenv("DATA_BUCKET", raising=False)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "opt-models"))  # = /opt/models in the image
    baked = tmp_path / "opt-models" / FT
    baked.mkdir(parents=True)
    (baked / "model.onnx").write_bytes(b"tuned weights")
    good = hashlib.sha256(b"tuned weights").hexdigest()
    emb = api_main.query_encoder(_rag_manifest(FT, good))
    assert emb.model_name == FT and emb.model_dir == baked  # opened from the image, nothing downloaded
    with pytest.raises(HTTPException) as e:                 # index built with other bytes: refuse, do not guess
        api_main.query_encoder(_rag_manifest(FT, "0" * 64))
    assert e.value.status_code == 503 and "not the model that built the rag index" in e.value.detail
    with pytest.raises(HTTPException) as e:                 # neither in the image nor in a bucket
        api_main.query_encoder(_rag_manifest("models/embedding/20990101T000000Z-zzzzzz/onnx", good))
    assert e.value.status_code == 503 and "unavailable" in e.value.detail


@pytest.mark.integration
def test_search_is_503_when_the_index_was_built_with_another_encoder(client, snapshot, tmp_path, monkeypatch):
    """End to end: /api/search answers 503 (never neighbours from another vector space) if the encoder in the image
    is not the one the rag manifest recorded."""
    import json

    import chromadb

    from conftest import RAG_SID

    rag_dir = snapshot / "rag" / RAG_SID
    chromadb.PersistentClient(path=str(rag_dir / "chroma")).create_collection(
        "papers_test", embedding_function=None, metadata={"hnsw:space": "cosine"})
    (rag_dir / "manifest.json").write_text(json.dumps(_rag_manifest(FT, "f" * 64)))
    (rag_dir / "embedder.joblib").write_bytes(b"")
    monkeypatch.delenv("EMBEDDING_BACKEND", raising=False)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "opt-models"))
    (tmp_path / "opt-models" / FT).mkdir(parents=True)
    (tmp_path / "opt-models" / FT / "model.onnx").write_bytes(b"another export")
    api_main._retriever.cache_clear()
    r = client.get("/api/search", params={"q": "vlm on phones"})
    assert r.status_code == 503 and "rebuild the api image or rerun rag" in r.json()["detail"]

@pytest.mark.parametrize("params, status", [
    ({"q": "vlm on phones"}, 200),
    ({"q": "ab"}, 422),            # min_length=3
    ({}, 422),                     # q is required
    ({"q": "vlm", "k": 0}, 422),   # k in 1..20
    ({"q": "vlm", "k": 21}, 422),
])
def test_search_validation(client, params, status):
    r = client.get("/api/search", params=params)
    assert r.status_code == status
    if status == 200:
        assert r.json() == {"query": params["q"], "results": []}  # empty knowledge base


def test_meta_lists_snapshots_and_missing_stages(client):
    from conftest import SID

    body = client.get("/api/meta").json()
    assert body["trends"]["snapshot_id"] == SID and body["topics"]["code_version"] == {"git_commit": "test"}
    assert body["raw"] is None and body["processed"] is None  # not in the tiny snapshot -> None, not an error


# /api/meta freshness (rules-based data monitoring): the fixture snapshot is dated 2026-10-20, so it is stale by
# now; a processed manifest makes data_until / warehouse_vs_snapshot appear. Nothing here may raise: a broken
# manifest must leave the endpoint working.
def test_meta_freshness_flags_stale_data_and_newer_warehouse(client, snapshot):
    import json

    from conftest import SID

    (snapshot / "processed" / SID).mkdir(parents=True)
    (snapshot / "processed" / "LATEST").write_text(SID + "\n")
    (snapshot / "processed" / SID / "manifest.json").write_text(json.dumps(
        {"created_at": "2026-10-21T00:00:00+00:00",  # one day after the trends snapshot -> warehouse newer
         "metrics": {"warehouse_rows": 281206, "date_range": ["2023-09-01 00:00:00+00:00", "2026-09-20 23:54:38+00:00"]}}))
    body = client.get("/api/meta").json()
    fr = body["freshness"]
    assert fr["stale"] is True and fr["snapshot_age_hours"] > 24
    assert fr["data_until"] == "2026-09-20 23:54:38+00:00" and fr["rows"]["warehouse"] == 281206
    assert fr["warehouse_vs_snapshot"]["warehouse_newer"] is True


def test_meta_freshness_survives_a_broken_manifest(client, snapshot):
    import json

    from conftest import SID

    (snapshot / "trends" / SID / "manifest.json").write_text(json.dumps({"created_at": "not a date"}))
    body = client.get("/api/meta").json()
    assert body["freshness"]["stale"] is None and body["freshness"]["snapshot_age_hours"] is None


# Public Cloud Run URL: without WATCHLIST_WRITE the in-memory watchlist is read-only (anyone could otherwise
# POST / DELETE a set shared by every visitor). GET keeps working and /health says so for the frontend.
def test_watchlist_is_read_only_unless_enabled(client, monkeypatch):
    monkeypatch.delenv("WATCHLIST_WRITE", raising=False)
    assert client.get("/health").json()["watchlist_writable"] is False
    assert client.get("/api/watchlist").json() == {"topic_ids": []}
    assert client.post("/api/watchlist/2").status_code == 403
    assert client.delete("/api/watchlist/2").status_code == 403
    assert client.get("/api/watchlist").json() == {"topic_ids": []}  # nothing was written
    monkeypatch.setenv("WATCHLIST_WRITE", "true")
    assert client.post("/api/watchlist/2").json() == {"topic_ids": [2]}


def test_watchlist_add_is_idempotent_and_remove(client):
    assert client.post("/api/watchlist/2").json() == {"topic_ids": [2]}
    assert client.post("/api/watchlist/0").json() == {"topic_ids": [0, 2]}
    assert client.post("/api/watchlist/2").json() == {"topic_ids": [0, 2]}  # a set: no duplicates
    assert client.delete("/api/watchlist/2").json() == {"topic_ids": [0]}
    assert client.delete("/api/watchlist/7").json() == {"topic_ids": [0]}  # removing an absent id is fine


# ------------------------------------------------------------------ system: one full user flow
@pytest.mark.system
def test_user_flow_dashboard_to_detail_to_explain_to_watchlist(client):
    """Screen 1 -> Screen 2 -> 'why is it rising' -> Screen 3, the way the frontend calls the API."""
    top = client.get("/api/trends", params={"limit": 3}).json()["topics"][0]
    detail = client.get(f"/api/topics/{top['topic_id']}").json()
    assert detail["trend"]["topic_id"] == top["topic_id"] and detail["daily"] and detail["recent_posts"]
    why = client.get(f"/api/topics/{top['topic_id']}/explain").json()
    assert why["topic_id"] == top["topic_id"] and why["explanation"]
    assert client.post(f"/api/watchlist/{top['topic_id']}").json()["topic_ids"] == [top["topic_id"]]


# Related topics from the trends stage's related.json (semantic + time-series signals, with reasons). The
# fixture snapshot has no related.json, so test_topic_detail_series_posts_and_related covers the keyword fallback.
def test_topic_detail_uses_related_json_when_present(client, snapshot):
    import json

    from conftest import SID

    (snapshot / "trends" / SID / "related.json").write_text(json.dumps({
        "version": "related-v1", "semantic_source": "embedding_centroids", "topics": {
            "1": [{"topic_id": 2, "label": "robot learning", "score": 0.5, "semantic": 0.1, "correlation": 0.62,
                   "lag_days": 3, "reasons": ["leads"]},
                  {"topic_id": 0, "label": "diffusion language models", "score": 0.4, "semantic": 0.6,
                   "correlation": None, "lag_days": 0, "reasons": ["similar_meaning"]}]}}))
    api_main._load.cache_clear()
    rel = client.get("/api/topics/1").json()["related_topics"]
    assert [r["topic_id"] for r in rel] == [2, 0]  # the stage's order, not keyword overlap
    assert rel[0]["reasons"] == ["leads"] and rel[0]["lag_days"] == 3 and rel[0]["method"] == "related-v1"
    # a topic missing from related.json falls back to shared keywords instead of an empty list
    rel0 = client.get("/api/topics/0").json()["related_topics"]
    assert [r["topic_id"] for r in rel0] == [1] and rel0[0]["reasons"] == ["shared_keywords"]


# /api/meta model_monitoring: read from trends/<sid>/monitoring.json (written by the trends stage); every alert is
# logged again as a WARNING "model monitoring: ..." so the Cloud Monitoring policy can fire from the api.
def test_meta_reports_model_monitoring_and_logs_alerts(client, snapshot, caplog):
    import json
    import logging

    from conftest import SID

    body = client.get("/api/meta").json()
    assert body["model_monitoring"] is None  # snapshot without monitoring.json: no section, no error
    (snapshot / "trends" / SID / "monitoring.json").write_text(json.dumps({
        "status": "warning", "alerts": ["input drift: feature log_growth PSI 0.41 > 0.25"],
        "thresholds": {"psi_alert": 0.25},
        "feature_drift": {"psi": {"log_growth": 0.41}, "max_psi": 0.41, "alert": ["log_growth"]},
        "prediction_drift": {"psi": 0.05},
        "realized": {"prediction_asof": "2026-10-10", "precision_at_k": 0.6, "base_rate": 0.2},
        "realized_history": [{"prediction_asof": "2026-10-10", "precision_at_k": 0.6}]}))
    with caplog.at_level(logging.WARNING):
        mm = client.get("/api/meta").json()["model_monitoring"]
    assert mm["status"] == "warning" and mm["drifted_features"] == ["log_growth"] and mm["score_psi"] == 0.05
    assert mm["realized"]["precision_at_k"] == 0.6
    assert any("model monitoring: input drift" in r.getMessage() for r in caplog.records)



# A url in a post used to become one long "word" in the topic keywords (BERTopic drops punctuation). The api
# removes such debris from keywords and labels of snapshots that already exist, in /api/trends and /api/topics.
def test_url_debris_is_removed_from_topic_keywords_and_labels(client, snapshot):
    import json

    from conftest import SID

    bad = "httpswwwthevergecomaiartificialintelligence1013195aiagentsblockedweb"
    path = snapshot / "topics" / SID / "topics.json"
    topics = json.loads(path.read_text())
    topics[2].update(label=f"websites closing / agents {bad} / doors ai",
                     keywords=["websites closing", f"agents {bad}", "doors ai", bad, "closing doors",
                               "carmackstatus2032460578669691171"])
    path.write_text(json.dumps(topics))
    tpath = snapshot / "trends" / SID / "trends.json"
    trends = json.loads(tpath.read_text())
    trends["topics"][0].update(label=topics[2]["label"], keywords=topics[2]["keywords"])
    tpath.write_text(json.dumps(trends))
    api_main._load.cache_clear()
    topic = client.get("/api/topics/1").json()["topic"]
    assert topic["label"] == "websites closing / doors ai / closing doors"
    assert topic["keywords"] == ["websites closing", "doors ai", "closing doors"]
    card = client.get("/api/trends").json()["topics"][0]
    assert card["label"] == topic["label"] and card["keywords"] == topic["keywords"]
    assert client.get("/api/topics/0").json()["topic"]["label"] == "diffusion language models"  # untouched


# Post cards carry the clean title next to the raw text (the frontend shows the title, not "title + urls").
def test_post_cards_carry_the_title(client, snapshot):
    import pandas as pd

    path = snapshot / "warehouse" / "posts.parquet"
    posts = pd.read_parquet(path)
    posts["title"] = posts["text"].str.slice(0, 12)
    posts.to_parquet(path)
    api_main._load.cache_clear()
    card = client.get("/api/topics/1").json()["recent_posts"][0]
    assert card["title"] == card["text"][:12]
