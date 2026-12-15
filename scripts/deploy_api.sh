#!/usr/bin/env bash
# Deploy (or redeploy) the api image to Cloud Run.  Usage: just deploy-api [image-tag]
#
# Reads from .env:  GCP_PROJECT   project that runs the service (and bills Vertex AI calls)
#                   GCP_REGION    Cloud Run region (= the Artifact Registry and bucket region)
#                   GAR_REPO      Artifact Registry repo the images were pushed to (scripts/push_images.sh)
#                   DATA_BUCKET   gs://... the api serves from
# Optional:         API_IMAGE     full image ref; default <region>-docker.pkg.dev/<project>/<repo>/api:<tag>
#                                (set DOCKERHUB_ORG instead to use docker.io/<org>/researchpulse-api:<tag>)
#                   API_SA        runtime service account email; default: the client_email of the key file in
#                                 GOOGLE_APPLICATION_CREDENTIALS (the team's data service account, shared with the
#                                 data pipeline; the live MS3 service still runs as it). The key file itself is NOT
#                                 uploaded: on Cloud Run the account is *attached* to the service and ADC uses it
#                                 directly. The GKE deployment uses its own account instead (researchpulse-api-gke,
#                                 src/deployment/__main__.py).
#                   API_MEMORY    default 4Gi (the api loads the whole warehouse + the Chroma index + MiniLM)
#                   API_PUBLIC    "true" (default) = anyone can call it; "false" = only principals with run.invoker
#
# Who runs this: your own gcloud login (`gcloud auth login`) needs permission to deploy to Cloud Run and to attach
# API_SA (roles/iam.serviceAccountUser on it). If your account has no rights on the project, authenticate gcloud as
# the service account once: gcloud auth activate-service-account --key-file secrets/<key>.json
#
# What the service gets and why:
#   --service-account API_SA     runtime identity: reads the bucket, calls Gemini on Vertex AI. No key file anywhere;
#                                rp_common/remote.py and api.generate() use ADC.
#   no CHROMA_HOST               so the api opens the file-based index rag/<sid>/chroma/ pulled from the bucket
#   GOOGLE_CLOUD_PROJECT         switches /explain to Gemini on Vertex AI (see api/main.py: llm_backend)
#   no --port                    uvicorn reads $PORT, which Cloud Run sets to 8080
#   --concurrency 4, --cpu 2     a few parallel retrievals per instance; requests are CPU-bound (embedding + HNSW)
#   --min-instances 0            scale to zero: no cost while idle (a cold start downloads the snapshot, ~30-60 s)
#   --timeout 300                /explain may wait on retrieval + Gemini
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
: "${GCP_PROJECT:?set in .env}" "${GCP_REGION:?set in .env}" "${DATA_BUCKET:?set in .env}"
TAG="${1:-${IMAGE_TAG:-$(git rev-parse --short HEAD)}}"
if [ -n "${API_IMAGE:-}" ]; then IMAGE="$API_IMAGE"
elif [ -n "${DOCKERHUB_ORG:-}" ]; then IMAGE="docker.io/${DOCKERHUB_ORG}/researchpulse-api:${TAG}"
else IMAGE="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/${GAR_REPO:-researchpulse}/api:${TAG}"; fi
if [ -z "${API_SA:-}" ]; then
  KEY="${GOOGLE_APPLICATION_CREDENTIALS:-}"; [ -f "$KEY" ] || KEY="secrets/$(basename "${KEY:-data-service-account.json}")"
  [ -f "$KEY" ] && API_SA="$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['client_email'])" "$KEY")"
fi
: "${API_SA:?no API_SA and no key file to read the service-account email from}"
AUTH_FLAG=$([ "${API_PUBLIC:-true}" = "true" ] && echo --allow-unauthenticated || echo --no-allow-unauthenticated)
echo "image: $IMAGE"; echo "runtime service account: $API_SA"

gcloud run deploy researchpulse-api \
  --project="$GCP_PROJECT" --region="$GCP_REGION" \
  --image="$IMAGE" \
  --service-account="$API_SA" \
  $AUTH_FLAG --min-instances="${API_MIN_INSTANCES:-0}" --cpu-boost --max-instances=2 \
  --cpu=2 --memory="${API_MEMORY:-4Gi}" --concurrency=4 --timeout=300 \
  --set-env-vars="DATA_BUCKET=${DATA_BUCKET},GOOGLE_CLOUD_PROJECT=${GOOGLE_CLOUD_PROJECT:-$GCP_PROJECT},GOOGLE_CLOUD_LOCATION=${GOOGLE_CLOUD_LOCATION:-global},GEMINI_MODEL=${GEMINI_MODEL:-gemini-3.5-flash}"

URL=$(gcloud run services describe researchpulse-api --project="$GCP_PROJECT" --region="$GCP_REGION" --format='value(status.url)')
echo "deployed: $URL"
echo "smoke:    curl $URL/health && curl '$URL/api/trends?limit=3'"
