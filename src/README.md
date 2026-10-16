# src/

One folder per container. Each service is a small Python package with its own dependencies
(`requires-python = ">=3.10"`; the images use Python 3.12):

```
src/<folder>/
├── Dockerfile        # python:3.12-slim + uv, build context = repo root
├── pyproject.toml    # dependencies + console script `rp-<stage>`
├── uv.lock           # pinned versions (uv sync --locked)
├── README.md         # what the container does, inputs/outputs, how to run it alone
├── <package>/        # the code, e.g. data-collector/ingestion/main.py
└── tests/            # unit tests, copied into the image and run inside the container (just test)
                      # (ingestion, preprocessing, rag, trends)
```

| Service (compose name) | Folder / package | Type | Reads | Writes | README |
|---|---|---|---|---|---|
| `ingestion` | `data-collector/ingestion` | one-shot job | Hacker News, arXiv, Hugging Face, Google Trends APIs | `data/raw/<sid>/` | [→](data-collector/README.md) |
| `preprocessing` | `data-processor/preprocessing` | one-shot job | `raw/<sid>` | `processed/<sid>/` (incl. `google_trends.parquet`), `warehouse/posts.parquet` | [→](data-processor/README.md) |
| `topic_model` | `model-training/topic_model` | one-shot job | warehouse | `topics/<sid>/` | [→](model-training/README.md) |
| `trends` | `trend-scoring/trends` | one-shot job | warehouse + topics | `trends/<sid>/` (LSTM ranking + backtest) | [→](trend-scoring/README.md) |
| `rag` | `rag-indexer/rag` | one-shot job | paper knowledge base `data/kb/raw/` + arXiv from the warehouse | ChromaDB + `rag/<sid>/` | [→](rag-indexer/README.md) |
| `api` | `api-service/api` | long-running | latest snapshots + ChromaDB | HTTP :8000 | [→](api-service/README.md) |
| `frontend` | `frontend-app/` (static files) | long-running | `/api` | HTTP :8080 | [→](frontend-app/README.md) |

The shared code (snapshot IDs, manifests, logging, embeddings) is the `rp_common` package in
[`shared/`](shared/README.md). `mcp-service/`, `model-deploy/`, `ml-workflow/` and `deployment/` are
template placeholders for later milestones.

**Common environment** (set by `docker-compose.yml`, `.env` and the Dockerfiles): `DATA_BUCKET` (the shared GCS
bucket every container pulls its inputs from and pushes its outputs to), `GOOGLE_APPLICATION_CREDENTIALS`
(service-account key, mounted from `./secrets`), `DATA_ROOT=/app/data` (local cache), `PIPELINE_CONFIG=/app/configs/pipeline.yaml`,
`LOG_DIR`, `FASTEMBED_CACHE_PATH`, `GIT_COMMIT`. `SNAPSHOT_ID=<sid>` pins any stage to an exact data version.

```bash
docker compose run --rm <service>                      # run one stage on the latest data
docker compose run --rm -e SNAPSHOT_ID=<sid> <service>    # run one stage on a pinned snapshot
scripts/run_local.sh <service>                         # same, without Docker (uv venv)
just lock                                              # refresh every uv.lock
just test                                              # unit tests inside the ingestion, preprocessing, rag, trends containers
just test-local                                        # same tests without Docker
```
