# services/

One folder per container. Each service is a small Python package with its own dependencies
(`requires-python = ">=3.10"`; the images use Python 3.12):

```
services/<name>/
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
| `ingestion` | one-shot job | HN, arXiv, Meta Kaggle, Hugging Face, Google Trends (or `data/sample/`) | `data/raw/<sid>/` | [→](ingestion/README.md) |
| `preprocessing` | one-shot job | `raw/<sid>` | `processed/<sid>/` (incl. `google_trends.parquet`), `warehouse/posts.parquet` | [→](preprocessing/README.md) |
| `topic_model` | one-shot job | warehouse | `topics/<sid>/` | [→](topic_model/README.md) |
| `trends` | one-shot job | warehouse + topics | `trends/<sid>/` | [→](trends/README.md) |
| `rag` | one-shot job | paper knowledge base `data/kb/raw/` + arXiv from the warehouse | ChromaDB + `rag/<sid>/` | [→](rag/README.md) |
| `api` | long-running | latest snapshots + ChromaDB | HTTP :8000 | [→](api/README.md) |

The frontend lives in [`../frontend`](../frontend/README.md), and the shared code (snapshot IDs, manifests,
logging, embeddings) is in [`../libs/rp_common`](../libs/rp_common/README.md).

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
