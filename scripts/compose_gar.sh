#!/usr/bin/env bash
# docker compose with images from Google Artifact Registry (docker-compose.gar.yml override).
#   scripts/compose_gar.sh pull               # just pull-images
#   scripts/compose_gar.sh up -d --no-build   # just run-gar
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# .env is sourced (and exported) so GCP_PROJECT / GCP_REGION / GAR_REPO / IMAGE_TAG are available for the registry
# path below; compose itself also reads .env for env_file. Pulling needs `gcloud auth configure-docker
# <GCP_REGION>-docker.pkg.dev` once on the machine (docker then uses gcloud's credentials, nothing stored in the repo).
[ -f .env ] && set -a && . ./.env && set +a
: "${GCP_PROJECT:?set GCP_PROJECT in .env}"
export GAR_REGISTRY="${GCP_REGION:-us-east1}-docker.pkg.dev/$GCP_PROJECT/${GAR_REPO:-researchpulse}"
echo "using images from $GAR_REGISTRY (tag ${IMAGE_TAG:-0.2.0})"
# exec: the script is replaced by docker compose, so its exit code (and Ctrl-C) pass straight through.
exec docker compose -f docker-compose.yml -f docker-compose.gar.yml "$@"
