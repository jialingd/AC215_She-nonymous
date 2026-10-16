#!/usr/bin/env bash
# Manual sync between the local data/ folder and the shared GCS bucket (the same place the containers read and
# write when DATA_BUCKET is set). Normally not needed: every pipeline stage pulls / pushes its own files.
# Useful to seed the bucket once from an existing local data/ folder, or to copy everything to a new machine.
#
#   just gcs-push     # data/ -> $DATA_BUCKET
#   just gcs-pull     # $DATA_BUCKET -> data/
#   scripts/sync_gcs.sh push --dry-run
#
# Bucket: DATA_BUCKET from .env (e.g. gs://<project>-researchpulse-data/data); if it is not set,
# gs://$GCS_BUCKET/data with GCS_BUCKET defaulting to <GCP_PROJECT>-researchpulse-data.
# Not synced: the model download cache, logs and the ChromaDB server files (rebuilt by `rag`).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -f .env ] && set -a && . ./.env && set +a

DIRECTION="${1:-push}"
DRY="${2:-}"
PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${GCP_REGION:-us-east1}"
DEST="${DATA_BUCKET:-gs://${GCS_BUCKET:-${PROJECT}-researchpulse-data}/data}"
DEST="${DEST%/}"
BUCKET="${DEST#gs://}"; BUCKET="gs://${BUCKET%%/*}"
EXCLUDE='^(\.model_cache|logs|chroma|chroma_server)/'   # regex on relative paths

# create the bucket once (uniform access, same region as the VM)
if ! gcloud storage buckets describe "$BUCKET" >/dev/null 2>&1; then
  if [ "$DIRECTION" = "push" ]; then
    gcloud storage buckets create "$BUCKET" --project "$PROJECT" --location "$REGION" \
      --uniform-bucket-level-access
  else
    echo "bucket $BUCKET does not exist"; exit 1
  fi
fi

ARGS=(--recursive --exclude "$EXCLUDE")
[ "$DRY" = "--dry-run" ] && ARGS+=(--dry-run)

case "$DIRECTION" in
  push) mkdir -p data; gcloud storage rsync "${ARGS[@]}" data "$DEST" ;;
  pull) mkdir -p data; gcloud storage rsync "${ARGS[@]}" "$DEST" data ;;
  *) echo "usage: $0 push|pull [--dry-run]"; exit 1 ;;
esac
echo "$DIRECTION done: data/ <-> $DEST"
