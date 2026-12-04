#!/usr/bin/env bash
# Deploy (or redeploy) the api + frontend to the GKE cluster (MS5). Usage: bash scripts/deploy_k8s.sh [image-tag]
#
# Runs by hand or in CI (job deploy in .github/workflows/ci.yml, on every merge to main). Steps:
#   1. resolve the images <registry>/{api,frontend}:<tag> to their DIGESTS, so the cluster runs exactly the bytes CI
#      tested and promoted (a tag can move, a digest cannot)
#   2. render src/deployment/k8s/*.yaml with envsubst and `kubectl apply` them (rolling update, old pods keep serving)
#   3. wait for the rollout; then smoke-test the api (port-forward) and the public app URL
#   4. if the rollout or the smoke test fails: put the previously running images back and exit 1
#
# Reads from .env (locally) or the environment (CI): GCP_PROJECT, GCP_REGION, GAR_REPO, DATA_BUCKET
# Optional: API_IMAGE / FRONTEND_IMAGE  full image refs (skip the registry lookup)
#           API_GSA        default researchpulse-api-gke@<project>.iam.gserviceaccount.com (Pulumi output)
#           FRONTEND_IP    default: the static address researchpulse-frontend (Pulumi output)
#           GKE_CLUSTER    default researchpulse;  SKIP_GET_CREDENTIALS=1 when kubectl is already configured (CI)
#           GEMINI_MODEL / GOOGLE_CLOUD_LOCATION  default gemini-3.5-flash / global (as deploy_api.sh)
#           SKIP_SMOKE=1   no smoke test / no automatic rollback
# Needs: gcloud (+ gke-gcloud-auth-plugin), kubectl, envsubst (gettext), crane (for the digests; falls back to gcloud).
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f .env ] && set -a && . ./.env && set +a
: "${GCP_PROJECT:?set in .env}" "${GCP_REGION:?set in .env}" "${DATA_BUCKET:?set in .env}"
NS=researchpulse
TAG="${1:-${IMAGE_TAG:-$(git rev-parse --short=7 HEAD)}}"
REGISTRY="${GCP_REGION}-docker.pkg.dev/${GCP_PROJECT}/${GAR_REPO:-researchpulse}"

digest_of() {  # <image:tag> -> <image>@sha256:...
  local ref="$1" d
  if command -v crane >/dev/null; then d="$(crane digest "$ref")"
  else d="$(gcloud artifacts docker images describe "$ref" --format='value(image_summary.digest)')"; fi
  [ -n "$d" ] || { echo "no digest for $ref: was it promoted (scripts/promote_images.sh $TAG)?" >&2; return 1; }
  echo "${ref%:*}@$d"
}
export API_IMAGE="${API_IMAGE:-$(digest_of "$REGISTRY/api:$TAG")}"
export FRONTEND_IMAGE="${FRONTEND_IMAGE:-$(digest_of "$REGISTRY/frontend:$TAG")}"
export API_GSA="${API_GSA:-researchpulse-api-gke@${GCP_PROJECT}.iam.gserviceaccount.com}"
export FRONTEND_IP="${FRONTEND_IP:-$(gcloud compute addresses describe researchpulse-frontend \
  --project "$GCP_PROJECT" --region "$GCP_REGION" --format='value(address)')}"
export GEMINI_MODEL="${GEMINI_MODEL:-gemini-3.5-flash}" GOOGLE_CLOUD_LOCATION="${GOOGLE_CLOUD_LOCATION:-global}"
export DATA_BUCKET GCP_PROJECT
echo "api:      $API_IMAGE"
echo "frontend: $FRONTEND_IMAGE"
echo "app:      http://$FRONTEND_IP"

if [ "${SKIP_GET_CREDENTIALS:-0}" != "1" ]; then
  gcloud container clusters get-credentials "${GKE_CLUSTER:-researchpulse}" --region "$GCP_REGION" --project "$GCP_PROJECT"
fi

# images running now, to roll back to if this deploy fails (empty on the very first deploy)
prev_image() { kubectl -n "$NS" get deployment "$1" -o jsonpath='{.spec.template.spec.containers[0].image}' 2>/dev/null || true; }
PREV_API="$(prev_image api)"; PREV_FRONTEND="$(prev_image frontend)"

# only these variables are substituted, so a literal $ elsewhere in the manifests stays untouched
VARS='${API_IMAGE} ${FRONTEND_IMAGE} ${API_GSA} ${FRONTEND_IP} ${DATA_BUCKET} ${GCP_PROJECT} ${GEMINI_MODEL} ${GOOGLE_CLOUD_LOCATION}'
for f in namespace api frontend; do envsubst "$VARS" < "src/deployment/k8s/$f.yaml"; echo "---"; done \
  | kubectl apply -f -

rollback() {
  echo "== $1: rolling back to the previous revision"
  if [ -n "$PREV_API" ]; then
    kubectl -n "$NS" set image deployment/api "api=$PREV_API"
    kubectl -n "$NS" set image deployment/frontend "frontend=$PREV_FRONTEND"
    kubectl -n "$NS" rollout status deployment/api --timeout=10m || true
    echo "rolled back to $PREV_API / $PREV_FRONTEND"
  else
    echo "first deploy: nothing to roll back to"
  fi
  exit 1
}

kubectl -n "$NS" rollout status deployment/api --timeout=10m || rollback "api rollout did not finish"
kubectl -n "$NS" rollout status deployment/frontend --timeout=5m || rollback "frontend rollout did not finish"
kubectl -n "$NS" get deployments,pods,services -o wide

[ "${SKIP_SMOKE:-0}" = "1" ] && exit 0
echo "== smoke test (api via port-forward, app via the public IP)"
kubectl -n "$NS" port-forward service/api 18001:8000 >/dev/null 2>&1 &
PF=$!
trap 'kill $PF 2>/dev/null || true' EXIT
sleep 3
# the LoadBalancer can take a minute to answer on a brand-new Service
for _ in $(seq 1 30); do curl -sf -m 5 "http://$FRONTEND_IP/" >/dev/null && break; sleep 5; done
API_URL=http://localhost:18001 APP_URL="http://$FRONTEND_IP" SMOKE_TIMEOUT=120 bash scripts/smoke_test.sh \
  || rollback "smoke test failed"
echo "deployed: http://$FRONTEND_IP"
