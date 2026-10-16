# src/

One folder per container. Each service is a small Python package with its own dependencies
(`requires-python = ">=3.10"`; the images use Python 3.12):

```
src/<name>/
├── Dockerfile        # python:3.12-slim + uv, build context = repo root
├── pyproject.toml    # dependencies + console script `rp-<name>`
├── uv.lock           # pinned versions (uv sync --locked)
├── README.md         # what the container does, inputs/outputs, how to run it alone
├── src/<name>/main.py
└── tests/            # unit tests, copied into the image and run inside the container (just test)
                      # (ingestion, preprocessing, rag, trends)
```

| Service | Type | Reads | Writes | README |
|---|---|---|---|---|
| `ingestion` (`data-collector/`) | one-shot job | HN, arXiv, Meta Kaggle, Hugging Face, Google Trends (or `data/sample/`) | `data/raw/<sid>/` | [→](data-collector/README.md) |
| `preprocessing` (`data-processor/`) | one-shot job | `raw/<sid>` | `processed/<sid>/` (incl. `google_trends.parquet`), `warehouse/posts.parquet` | [→](data-processor/README.md) |
| `topic_model` (`model-training/`) | one-shot job | warehouse | `topics/<sid>/` | [→](model-training/README.md) |
| `trends` (`trend-scoring/`) | one-shot job | warehouse + topics | `trends/<sid>/` | [→](trend-scoring/README.md) |
| `rag` (`rag-indexer/`) | one-shot job | paper knowledge base `data/kb/raw/` + arXiv from the warehouse | ChromaDB + `rag/<sid>/` | [→](rag-indexer/README.md) |
| `api` (`api-service/`) | long-running | latest snapshots + ChromaDB | HTTP :8000 | [→](api-service/README.md) |

The frontend lives in [`frontend-app/`](frontend-app/README.md), and the shared code (snapshot IDs, manifests,
logging, embeddings) is in [`shared/rp_common`](shared/rp_common/README.md).

**Common environment** (set by `docker-compose.yml`): `DATA_ROOT=/app/data`, `PIPELINE_CONFIG=/app/configs/pipeline.yaml`,
`LOG_DIR`, `FASTEMBED_CACHE_PATH`, `GIT_COMMIT`. `SNAPSHOT_ID=<sid>` pins any stage to an exact data version.

```bash
docker compose run --rm <service>                  # run one stage on the latest data
SNAPSHOT_ID=<sid> docker compose run --rm <service> # run one stage on a pinned snapshot
scripts/run_local.sh <service>                      # same, without Docker (uv venv)
just lock                                           # refresh every uv.lock
just test                                           # unit tests inside the ingestion, preprocessing, rag, trends containers
just test-local                                     # same tests without Docker
```
