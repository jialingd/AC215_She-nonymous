#!/usr/bin/env bash
# Run the pipeline WITHOUT Docker (each stage in its own uv venv). Useful for debugging a stage.
# The official way to run is `just run` (Docker Compose).
#   EMBEDDING_BACKEND=tfidf scripts/run_local.sh          # offline, no model download
#   scripts/run_local.sh preprocessing topic_model        # run selected stages only
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export DATA_ROOT="${DATA_ROOT:-$ROOT/data}" REPO_ROOT="$ROOT" PIPELINE_CONFIG="$ROOT/configs/pipeline.yaml"
export LOG_DIR="${LOG_DIR:-$ROOT/data/logs}" FASTEMBED_CACHE_PATH="${FASTEMBED_CACHE_PATH:-$ROOT/data/.model_cache}"
[ -f "$ROOT/.env" ] && set -a && . "$ROOT/.env" && set +a
STAGES=("${@:-ingestion preprocessing topic_model trends rag}")
for s in ${STAGES[@]}; do
  echo "================ $s ================"
  (cd "$ROOT/$(bash "$ROOT/scripts/service_dir.sh" $s)" && uv run --locked --no-dev "rp-$s")
done
