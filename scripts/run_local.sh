#!/usr/bin/env bash
# Run the pipeline WITHOUT Docker (each stage in its own uv venv). Useful for debugging a stage.
# The official way to run is `just run` (Docker Compose).
#   EMBEDDING_BACKEND=tfidf scripts/run_local.sh          # offline, no model download
#   scripts/run_local.sh preprocessing topic_model        # run selected stages only
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
# Same variables docker-compose.yml sets inside the containers, but pointing at host paths. .env is sourced afterwards,
# so it can override them. GOOGLE_APPLICATION_CREDENTIALS=/secrets/<key>.json from .env does not exist on the host;
# rp_common/remote.py then falls back to <repo>/secrets/<key>.json. CHROMA_HOST is not set, so rag uses an embedded
# ChromaDB in data/chroma instead of the chromadb server.
export DATA_ROOT="${DATA_ROOT:-$ROOT/data}" REPO_ROOT="$ROOT" PIPELINE_CONFIG="$ROOT/configs/pipeline.yaml"
export LOG_DIR="${LOG_DIR:-$ROOT/data/logs}" FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-$ROOT/data/.model_cache}"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
STAGES=("${@:-ingestion preprocessing topic_model trends rag}")
for s in ${STAGES[@]}; do
  echo "================ $s ================"
  # each stage runs in its own uv project venv (src/<dir>/.venv) from its uv.lock, mirroring one container per stage
  (cd "$ROOT/$(bash "$ROOT/scripts/service_dir.sh" $s)" && uv run --locked --no-dev "rp-$s")
done
