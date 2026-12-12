# Test coverage (MS5)

Measured in CI on every pull request (job `test`, line + branch coverage with pytest-cov, `.coveragerc`). Numbers
below are from CI run #75 (PR #14, commit 112c34c); every run's summary page shows the current table per container,
and `coverage.xml` with the exact missed lines is attached to the run as `reports-<container>`.

**Gate: 70 % on the API and backend code** = the FastAPI service (`src/api-service/api`) plus the shared backend
library it runs on (`src/shared/rp_common`: data store, snapshot versioning, config, logging, secrets, embeddings).
CI fails below 70 % (`--cov=api --cov=rp_common --cov-fail-under=70`). Current: **87 %**.

The pipeline / ML containers (ingestion, preprocessing, topic_model, trends, rag, embedding_tuner) run their unit and
integration tests on every PR as well, without a gate; their batch entry points are exercised by the real pipeline
runs (docker compose, Vertex AI) rather than unit tests, see below.

Run locally: `just cov` (api), or in any container folder
`uv run --locked --with pytest --with pytest-cov pytest tests --cov=<package> --cov-config=../../.coveragerc --cov-report=term-missing`.

## API and backend (gated, 87 %)

| Module | Cover | Not covered by tests, and why |
|---|---|---|
| `api/main.py` | 93 % | the real Gemini call on Vertex AI (`generate()` with ADC credentials) and the bucket refresh against real GCS; tests use the template fallback and a `file://` bucket stand-in |
| `api/chat.py` | 87 % | parts of the tool-calling loop that only run with a live Gemini model (tests run without an LLM) |
| `api/warmup.py` | 91 % | mostly the parallel chunked downloads from real GCS on a cold instance |
| `api/post_search.py` | 96 % | — |
| `rp_common/embeddings.py` | 38 % | loading the ONNX MiniLM through fastembed (downloads ~90 MB) and pulling the fine-tuned encoder from the bucket; covered by the e2e / integration runs of the real image and by `scripts/push_images.sh`'s check, not by unit tests |
| `rp_common/remote.py` | 85 % | `_GCSStore` (the real `google-cloud-storage` client); every pull / push path is tested with the `file://` store, the GCS client itself is not mocked |
| `rp_common/tracking.py` | 94 % | `wandb` missing from the venv (ImportError branch) |
| `rp_common/versioning.py`, `config.py`, `cli.py`, `logging_utils.py`, `secret_env.py` | 100 % | — |

Integration tests across the exposed API (job `api-integration`, `tests/test_live_api.py`): the api **image** serves
the test snapshot and every public endpoint is called over HTTP (status codes, validation errors, response shapes,
watchlist writes). The frontend's 24 Playwright tests (job `e2e`) cover the same api through the nginx proxy.

## Pipeline and ML containers (tested, not gated)

| Container | Cover | Lowest modules and what lacks tests |
|---|---|---|
| ingestion | 82 % (2026-12-12, measured locally with the command above; 64 % in CI run #75) | `import_huggingface_history.py` 0 % (one-off backfill importer, run once by hand), `import_arxiv_history.py` 68 %. The HTTP clients are now tested against a fake API at the `urlopen` boundary (`tests/test_huggingface_http.py`, `test_arxiv_http.py`, `test_hackernews_http.py`: pagination, retries and back-off, rate limits, error handling): `sources/huggingface.py` 49 → 99 %, `sources/arxiv.py` 69 → 87 %, `sources/hackernews.py` 85 → 93 %, `sources/hf_articles.py` 89 % |
| preprocessing | 46 % | `main.py` 39 %: mostly the end-to-end `main()` (pull raw snapshot from the bucket, write warehouse, push) |
| topic_model | 14 % | `main.py`: BERTopic fit (MiniLM embeddings → UMAP → HDBSCAN → c-TF-IDF) on the warehouse; too heavy for a unit test, validated by every pipeline run and its manifest metrics |
| trends | 66 % | `main.py` 33 % (orchestration: load snapshot, train LSTM, backtest, write trends.json) and `tune.py` 34 % (W&B sweep); the model code `sequence.py` 97 %, `monitoring.py` 95 %, `related.py` 95 % |
| rag | 79 % | mostly the ChromaDB server path and indexing of the full knowledge base (exact lines: `reports-rag`) |
| embedding_tuner | 67 % | mostly the full training loop and ONNX export with the real MiniLM (exact lines: `reports-embedding_tuner`) |

## Known gaps / next steps

- Done 2026-12-12: the Hacker News, arXiv and Hugging Face clients are tested against a fake API (hand-written
  responses in the shape of the live ones), which lifts ingestion from 64 % to 82 %. Still open: the responses are
  not recordings of live calls, so a change of a live API's format is only noticed by the nightly run; and the
  one-off history importers (`import_huggingface_history.py` 0 %).
- A smoke test of `preprocessing.main()` and `topic_model.main()` on a tiny synthetic warehouse (as the api tests do
  with `conftest.write_snapshot`) would cover the orchestration code.
