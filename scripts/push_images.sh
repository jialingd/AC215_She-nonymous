#!/usr/bin/env bash
# Build all ResearchPulse images and push them to Google Artifact Registry (GAR).
#
#   make push-images                      # uses GCP_PROJECT / GCP_REGION / GAR_REPO from .env
#   GCP_PROJECT=my-proj scripts/push_images.sh
#
# Each image is pushed twice: :<IMAGE_VERSION> (e.g. 0.2.0) and :<git short sha>, so the
# manifest's git_commit can always be traced back to the exact image.
# Needs: gcloud (logged in: `gcloud auth login`), docker, and the Artifact Registry API enabled.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
[ -f .env ] && set -a && . ./.env && set +a

PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${GCP_REGION:-us-east1}"
REPO="${GAR_REPO:-researchpulse}"
VERSION="${IMAGE_VERSION:-0.2.0}"
SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
SERVICES=(ingestion preprocessing topic_model trends rag api frontend)
[ -n "$PROJECT" ] || { echo "set GCP_PROJECT in .env (or run gcloud config set project <id>)"; exit 1; }
REGISTRY="$REGION-docker.pkg.dev/$PROJECT/$REPO"

echo "registry: $REGISTRY   version: $VERSION   commit: $SHA"

# 1) create the Docker repository once (no-op if it exists)
if ! gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPO" --repository-format=docker \
    --location "$REGION" --project "$PROJECT" --description "ResearchPulse container images"
fi

# 2) let docker push to GAR
gcloud auth configure-docker "$REGION-docker.pkg.dev" --quiet

# 3) build with docker compose (same Dockerfiles as `make run`), then tag + push
GIT_COMMIT="$SHA" docker compose build "${SERVICES[@]}"
for s in "${SERVICES[@]}"; do
  local_img="researchpulse/$s:$VERSION"
  for tag in "$VERSION" "$SHA"; do
    docker tag "$local_img" "$REGISTRY/$s:$tag"
    docker push "$REGISTRY/$s:$tag"
  done
done

echo "pushed ${#SERVICES[@]} images to $REGISTRY"
echo "list them:  gcloud artifacts docker images list $REGISTRY"
