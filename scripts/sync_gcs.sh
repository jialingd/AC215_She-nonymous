#!/usr/bin/env bash
# Sync versioned pipeline data (snapshots, warehouse, model artifacts, experiment logs) with a
# Google Cloud Storage bucket, so data and models live outside the VM and outside git.
#
#   make gcs-push        # data/  -> gs://$GCS_BUCKET/data/
#   make gcs-pull        # gs://$GCS_BUCKET/data/ -> data/   (e.g. on a fresh VM)
#   scripts/sync_gcs.sh push --dry-run
#
# What is synced: raw/ processed/ warehouse/ topics/ trends/ rag/ experiments/ (+ LATEST pointers
# and manifest.json files). Model artifacts (embeddings.npy, embedder.joblib, topics.json) live
# inside topics/<snapshot_id>/ and rag/<snapshot_id>/, so they are versioned the same way.
# Not synced: the model download cache, logs and the ChromaDB server files (rebuilt by `rag`).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -f .env ] && set -a && . ./.env && set +a

DIRECTION="${1:-push}"
DRY="${2:-}"
PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${GCP_REGION:-us-east1}"
BUCKET="${GCS_BUCKET:-${PROJECT}-researchpulse-data}"
DEST="gs://$BUCKET/data"
EXCLUDE='^(\.model_cache|logs|chroma|chroma_server|sample)/'   # regex on relative paths

# create the bucket once (uniform access, same region as the VM)
if ! gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1; then
  if [ "$DIRECTION" = "push" ]; then
    gcloud storage buckets create "gs://$BUCKET" --project "$PROJECT" --location "$REGION" \
      --uniform-bucket-level-access
  else
    echo "bucket gs://$BUCKET does not exist"; exit 1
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
