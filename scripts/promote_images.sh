#!/usr/bin/env bash
# Promote the images CI built and tested to Google Artifact Registry WITHOUT rebuilding them ("build once").
#
#   bash scripts/promote_images.sh            # HEAD's short sha (CI must have pushed this commit to GHCR)
#   bash scripts/promote_images.sh 1a2b3c4    # a specific commit
#
# CI (.github/workflows/ci.yml, job build) pushes every image once to ghcr.io/<owner>/researchpulse-<service>:<sha>;
# job e2e tests those exact images. This script copies each manifest to
#   <GCP_REGION>-docker.pkg.dev/<GCP_PROJECT>/<GAR_REPO>/<service>:<sha>  (+ :<IMAGE_VERSION>)
# with `crane copy`, which moves bytes registry-to-registry: the digest in Artifact Registry is identical to the one
# CI tested, and the script checks that. Afterwards deploy as before, e.g. just deploy-api <sha>.
#
# Runs in CI (job promote, push to main) or by hand. Needs crane (https://github.com/google/go-containerregistry,
# `brew install crane` / `go install github.com/google/go-containerregistry/cmd/crane@latest`), read access to
# GHCR (`gh auth token | crane auth login ghcr.io -u <user> --password-stdin`) and Artifact Registry write access
# (`gcloud auth configure-docker <region>-docker.pkg.dev`).
#
# Do not run `just push-images` for the same sha afterwards: it rebuilds and would overwrite :<sha> with a different
# digest (a different artifact). Keep it as the fallback for commits CI did not build.
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a

PROJECT="${GCP_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${GCP_REGION:-us-east1}"
REPO="${GAR_REPO:-researchpulse}"
VERSION="${IMAGE_VERSION:-0.3.0}"
OWNER="$(echo "${GHCR_OWNER:-jialingd}" | tr '[:upper:]' '[:lower:]')"
SHA="${1:-${IMAGE_TAG:-$(git rev-parse --short=7 HEAD)}}"
SERVICES=(ingestion preprocessing topic_model trends rag api frontend embedding_tuner)
[ -n "$PROJECT" ] || { echo "set GCP_PROJECT in .env (or run gcloud config set project <id>)"; exit 1; }
command -v crane >/dev/null || { echo "crane not found (see the header of this script)"; exit 1; }

SRC="ghcr.io/$OWNER/researchpulse"
DST="$REGION-docker.pkg.dev/$PROJECT/$REPO"
echo "promote $SRC-<service>:$SHA -> $DST/<service>:$SHA (+ :$VERSION)"

# create the Docker repository once (no-op if it exists), as push_images.sh does
if command -v gcloud >/dev/null && ! gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT" >/dev/null 2>&1; then
  gcloud artifacts repositories create "$REPO" --repository-format=docker \
    --location "$REGION" --project "$PROJECT" --description "ResearchPulse container images"
fi

for s in "${SERVICES[@]}"; do
  src="$SRC-$s:$SHA"
  digest="$(crane digest "$src")" || { echo "$src not found: did CI build + push this commit?"; exit 1; }
  crane copy "$src" "$DST/$s:$SHA"
  crane tag "$DST/$s:$SHA" "$VERSION"
  [ "$(crane digest "$DST/$s:$SHA")" = "$digest" ] || { echo "$s: digest changed while copying"; exit 1; }
  printf '%-16s %s@%s\n' "$s" "$DST/$s" "$digest"
done

echo "promoted ${#SERVICES[@]} images; deploy with: just deploy-api $SHA && just deploy-frontend $SHA (nightly: just deploy-nightly $SHA)"
