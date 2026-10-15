# services/

One folder per container. Each service is a small Python package with its own dependencies:

```
services/<name>/
├── Dockerfile        # python:3.12-slim + uv, build context = repo root
├── pyproject.toml    # dependencies + console script `rp-<name>`
├── uv.lock           # pinned versions (uv sync --locked)
├── README.md         # what the container does, inputs/outputs, how to run it alone
└── src/<name>/main.py
```

| Service | Type | Reads | Writes | README |
|---|---|---|---|---|
| `ingestion` | one-shot job | Reddit / X / HN APIs or `data/sample/` | `data/raw/<sid>/` | [→](ingestion/README.md) |
| `preprocessing` | one-shot job | `raw/<sid>` | `processed/<sid>/`, `warehouse/posts.parquet` | [→](preprocessing/README.md) |
| `topic_model` | one-shot job | warehouse | `topics/<sid>/` | [→](topic_model/README.md) |
| `trends` | one-shot job | warehouse + topics | `trends/<sid>/` | [→](trends/README.md) |
| `rag` | one-shot job | warehouse + topics | ChromaDB + `rag/<sid>/` | [→](rag/README.md) |
| `api` | long-running | latest snapshots + ChromaDB | HTTP :8000 | [→](api/README.md) |

The frontend lives in [`../frontend`](../frontend/README.md), and the shared code (snapshot IDs, manifests,
logging, embeddings) is in [`../libs/rp_common`](../libs/rp_common/README.md).

**Common environment** (set by `docker-compose.yml`): `DATA_ROOT=/app/data`, `PIPELINE_CONFIG=/app/configs/pipeline.yaml`,
`LOG_DIR`, `FASTEMBED_CACHE_PATH`, `GIT_COMMIT`. `SNAPSHOT_ID=<sid>` pins any stage to an exact data version.

```bash
docker compose run --rm <service>                  # run one stage on the latest data
SNAPSHOT_ID=<sid> docker compose run --rm <service> # run one stage on a pinned snapshot
scripts/run_local.sh <service>                      # same, without Docker (uv venv)
make lock                                           # refresh every uv.lock
```
