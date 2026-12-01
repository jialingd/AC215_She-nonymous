#!/usr/bin/env bash
# Build all ResearchPulse images for linux/amd64 and push them to Google Artifact Registry (GAR).
#
#   just push-images                      # uses GCP_PROJECT / GCP_REGION / GAR_REPO from .env
#   IMAGE_VERSION=0.3.1 just push-images  # another release tag
#   GCP_PROJECT=my-proj scripts/push_images.sh
#
# Registry: <GCP_REGION>-docker.pkg.dev/<GCP_PROJECT>/<GAR_REPO>/<service>, e.g.
#   us-east1-docker.pkg.dev/unique-voice-511517-b8/researchpulse/api:0.3.0
# Each image is pushed with two tags: :<IMAGE_VERSION> (release, default 0.3.0) and :<git short sha>, so the
# git_commit recorded in a data manifest can always be traced back to the exact image. Vertex AI Pipelines and
# Cloud Run should reference the :<git sha> tag (immutable in practice) rather than the moving release tag.
#
# Platform: Vertex AI and Cloud Run only run linux/amd64 images. On an Apple Silicon Mac the default build would be
# arm64, so the build is forced to linux/amd64 (emulated on a Mac: slower, but the result runs in the cloud).
# Afterwards `just run` rebuilds native images for local use from the Docker cache.
#
# Needs: gcloud (`gcloud auth login`), docker, the Artifact Registry API enabled, and push access to the repo
# (project Editor or roles/artifactregistry.writer). No registry password is stored anywhere.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
# set -a exports every variable sourced from .env (GCP_PROJECT, GCP_REGION, GAR_REPO) to the commands below; no values are printed.
[ -f .env ] && set -a && . ./.env && set +a

PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${GCP_REGION:-us-east1}"
REPO="${GAR_REPO:-researchpulse}"
VERSION="${IMAGE_VERSION:-0.3.0}"          # tag pushed to the registry
LOCAL_TAG="0.2.0"                           # tag in docker-compose.yml `image:` names (what compose builds)
PLATFORM="${IMAGE_PLATFORM:-linux/amd64}"
SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
SERVICES=(ingestion preprocessing topic_model trends rag api frontend embedding_tuner)
[ -n "$PROJECT" ] || { echo "set GCP_PROJECT in .env (or run gcloud config set project <id>)"; exit 1; }
REGISTRY="$REGION-docker.pkg.dev/$PROJECT/$REPO"

# The :<sha> tag claims "this image = this commit": refuse to push uncommitted changes under that name.
if [ -n "$(git status --porcelain --untracked-files=no 2>/dev/null)" ] && [ "${ALLOW_DIRTY:-0}" != "1" ]; then
  echo "uncommitted changes in tracked files: commit first (or ALLOW_DIRTY=1 to push anyway)"; exit 1
fi

echo "registry: $REGISTRY  tags: $VERSION, $SHA  platform: $PLATFORM"

# 1) create the Docker repository once (no-op if it exists)
if ! gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPO" --repository-format=docker \
    --location "$REGION" --project "$PROJECT" --description "ResearchPulse container images"
fi

# 2) let docker push to GAR: gcloud becomes docker's credential helper for this host (short-lived tokens from
# the developer's own `gcloud auth login`; no password stored)
gcloud auth configure-docker "$REGION-docker.pkg.dev" --quiet

# 3) stage the rag query encoder (rag.embedding_model: the fine-tuned MiniLM export in the bucket) into the api's
# build context, so the image carries it (no download on a Cloud Run cold start); fails if it is not in the bucket
uv run --locked --project src/rag-indexer python scripts/stage_models.py

# 4) build with docker compose (same Dockerfiles as `just run`) for the cloud platform, check the architecture of
# every built image, then tag + push. GIT_COMMIT is not a build arg here; traceability comes from the :<sha> tag.
# COMPOSE_PROFILES=tuning: embedding_tuner sits behind a profile so `just run` never starts it
DOCKER_DEFAULT_PLATFORM="$PLATFORM" GIT_COMMIT="$SHA" COMPOSE_PROFILES=tuning docker compose build "${SERVICES[@]}"
# the api image must hold the encoder the rag config names (else every cold start would download it)
docker run --rm "researchpulse/api:$LOCAL_TAG" python -c "import sys; from rp_common import load_config; \
from rp_common.embeddings import is_local_model, model_cache; m = load_config()['rag']['embedding_model']; \
sys.exit(0 if not is_local_model(m) or (model_cache() / m / 'model.onnx').is_file() else 1)" \
  || { echo "researchpulse/api:$LOCAL_TAG lacks the rag query encoder (scripts/stage_models.py)"; exit 1; }
for s in "${SERVICES[@]}"; do
  local_img="researchpulse/$s:$LOCAL_TAG"
  arch="$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$local_img")"
  [ "$arch" = "$PLATFORM" ] || { echo "$local_img is $arch, expected $PLATFORM"; exit 1; }
  for tag in "$VERSION" "$SHA"; do
    docker tag "$local_img" "$REGISTRY/$s:$tag"
    docker push --quiet "$REGISTRY/$s:$tag"
  done
done

echo "pushed ${#SERVICES[@]} images ($PLATFORM) to $REGISTRY with tags $VERSION and $SHA"
echo "list them: gcloud artifacts docker images list $REGISTRY --include-tags"
