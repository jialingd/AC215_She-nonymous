#!/usr/bin/env bash
# Deploy (or redeploy) the api image to Cloud Run.  Usage: just deploy-api [image-tag]
#
# Reads from .env:  GCP_PROJECT   project that runs the service (and bills Vertex AI calls)
#                   GCP_REGION    Cloud Run region (keep it equal to the bucket's region: the api reads from it)
#                   DOCKERHUB_ORG the org the images were pushed to (scripts/push_images.sh)
#                   DATA_BUCKET   gs://... the api serves from
# Optional:         API_SA        runtime service account email (default api-sa@$GCP_PROJECT.iam.gserviceaccount.com)
#                   API_MEMORY    default 4Gi (the api loads the whole warehouse + the Chroma index + MiniLM)
#                   API_PUBLIC    "true" (default) = anyone can call it; "false" = only principals with run.invoker
#
# What the service gets and why:
#   --service-account api-sa     runtime identity: Storage Object Viewer on the bucket, Vertex AI User for Gemini.
#                                No key file anywhere; rp_common/remote.py and api.generate() use ADC.
#   no CHROMA_HOST               so the api opens the file-based index rag/<sid>/chroma/ pulled from the bucket
#   GOOGLE_CLOUD_PROJECT         switches /explain to Gemini on Vertex AI (see api/main.py: llm_backend)
#   no --port                    uvicorn reads $PORT, which Cloud Run sets to 8080
#   --concurrency 4, --cpu 2     a few parallel retrievals per instance; requests are CPU-bound (embedding + HNSW)
#   --min-instances 0            scale to zero: no cost while idle (a cold start downloads the snapshot, ~30-60 s)
#   --timeout 300                /explain may wait on retrieval + Gemini
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
: "${GCP_PROJECT:?set in .env}" "${GCP_REGION:?set in .env}" "${DOCKERHUB_ORG:?set in .env}" "${DATA_BUCKET:?set in .env}"
TAG="${1:-${IMAGE_TAG:-$(git rev-parse --short HEAD)}}"
API_SA="${API_SA:-api-sa@${GCP_PROJECT}.iam.gserviceaccount.com}"
AUTH_FLAG=$([ "${API_PUBLIC:-true}" = "true" ] && echo --allow-unauthenticated || echo --no-allow-unauthenticated)

gcloud run deploy researchpulse-api \
  --project="$GCP_PROJECT" --region="$GCP_REGION" \
  --image="docker.io/${DOCKERHUB_ORG}/researchpulse-api:${TAG}" \
  --service-account="$API_SA" \
  $AUTH_FLAG --min-instances=0 --max-instances=2 \
  --cpu=2 --memory="${API_MEMORY:-4Gi}" --concurrency=4 --timeout=300 \
  --set-env-vars="DATA_BUCKET=${DATA_BUCKET},GOOGLE_CLOUD_PROJECT=${GCP_PROJECT},GOOGLE_CLOUD_LOCATION=${GEMINI_LOCATION:-us-central1},GEMINI_MODEL=${GEMINI_MODEL:-gemini-2.5-flash}"

URL=$(gcloud run services describe researchpulse-api --project="$GCP_PROJECT" --region="$GCP_REGION" --format='value(status.url)')
echo "deployed: $URL"
echo "smoke:    curl $URL/health && curl '$URL/api/trends?limit=3'"
