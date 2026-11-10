#!/usr/bin/env bash
# Deploy (or redeploy) the frontend image to Cloud Run.  Usage: just deploy-frontend [image-tag]
#
# Reads from .env:  GCP_PROJECT   project that runs the service (same as the api)
#                   GCP_REGION    Cloud Run region (= the Artifact Registry region)
#                   GAR_REPO      Artifact Registry repo the images were pushed to (scripts/push_images.sh)
# Optional:         FRONTEND_IMAGE  full image ref; default <region>-docker.pkg.dev/<project>/<repo>/frontend:<tag>
#                                   (set DOCKERHUB_ORG instead to use docker.io/<org>/researchpulse-frontend:<tag>)
#                   API_UPSTREAM    the api URL nginx proxies /api to; default: the URL of the deployed
#                                   researchpulse-api service in the same project/region (just deploy-api first)
#                   FRONTEND_PUBLIC "true" (default) = anyone can open it; "false" = only principals with run.invoker
#
# Who runs this: your own gcloud login (`gcloud auth login`) with roles/run.admin on the project (and
# roles/iam.serviceAccountUser to attach the runtime account).
#
# What the service gets and why:
#   PORT (set by Cloud Run)      nginx listens on it: nginx.conf.template reads ${PORT}; no --port needed
#   API_UPSTREAM                 rendered into the nginx config at start-up, so the SAME image serves locally
#                                (api:8000) and on Cloud Run (the api's https URL)
#   --service-account            the frontend reads no bucket and calls no Google API, so it runs as a service
#                                account with no project roles (frontend-sa, created here if missing) instead of
#                                the default compute account, which has Editor on older projects
#   --cpu 1 --memory 256Mi       static files + reverse proxy; nginx needs almost nothing
#   --min-instances 0            scale to zero: no cost while idle (nginx cold-starts in ~1 s)
#   --timeout 130                > nginx's 120 s proxy_read_timeout, so /explain is cut by nginx, not Cloud Run
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
: "${GCP_PROJECT:?set in .env}" "${GCP_REGION:?set in .env}"
TAG="${1:-${IMAGE_TAG:-$(git rev-parse --short HEAD)}}"
if [ -n "${FRONTEND_IMAGE:-}" ]; then IMAGE="$FRONTEND_IMAGE"
elif [ -n "${DOCKERHUB_ORG:-}" ]; then IMAGE="docker.io/${DOCKERHUB_ORG}/researchpulse-frontend:${TAG}"
else IMAGE="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/${GAR_REPO:-researchpulse}/frontend:${TAG}"; fi

if [ -z "${API_UPSTREAM:-}" ]; then
  API_UPSTREAM=$(gcloud run services describe researchpulse-api --project="$GCP_PROJECT" --region="$GCP_REGION" \
                 --format='value(status.url)' 2>/dev/null || true)
fi
: "${API_UPSTREAM:?no API_UPSTREAM and no researchpulse-api service found: just deploy-api first}"
API_UPSTREAM="${API_UPSTREAM%/}"   # no trailing slash: proxy_pass must forward the request path unchanged

SA_NAME="frontend-sa"; SA="${SA_NAME}@${GCP_PROJECT}.iam.gserviceaccount.com"
if ! gcloud iam service-accounts describe "$SA" --project="$GCP_PROJECT" >/dev/null 2>&1; then
  gcloud iam service-accounts create "$SA_NAME" --project="$GCP_PROJECT" \
    --display-name="ResearchPulse frontend (Cloud Run runtime, no roles)"
fi
AUTH_FLAG=$([ "${FRONTEND_PUBLIC:-true}" = "true" ] && echo --allow-unauthenticated || echo --no-allow-unauthenticated)
echo "image: $IMAGE"; echo "api upstream: $API_UPSTREAM"; echo "runtime service account: $SA"

gcloud run deploy researchpulse-frontend \
  --project="$GCP_PROJECT" --region="$GCP_REGION" \
  --image="$IMAGE" \
  --service-account="$SA" \
  $AUTH_FLAG --min-instances=0 --max-instances=2 \
  --cpu=1 --memory=256Mi --concurrency=80 --timeout=130 \
  --set-env-vars="API_UPSTREAM=${API_UPSTREAM}"

URL=$(gcloud run services describe researchpulse-frontend --project="$GCP_PROJECT" --region="$GCP_REGION" --format='value(status.url)')
echo "deployed: $URL"
echo "smoke:    APP_URL=$URL API_URL=$API_UPSTREAM just smoke      (or: just smoke-cloud)"
