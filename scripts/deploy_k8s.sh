#!/usr/bin/env bash
# Deploy (or redeploy) the api + frontend to the GKE cluster (MS5). Usage: bash scripts/deploy_k8s.sh [image-tag]
#
# Runs by hand or in CI (job deploy in .github/workflows/ci.yml, on every merge to main). Steps:
#   1. resolve the images <registry>/{api,frontend}:<tag> to their DIGESTS, so the cluster runs exactly the bytes CI
#      tested and promoted (a tag can move, a digest cannot)
#   2. render src/deployment/k8s/*.yaml with envsubst and `kubectl apply` them (rolling update, old pods keep serving):
#      namespace, api, frontend, hpa (autoscaling) and, when the global IP exists, frontend-https (Ingress + cert)
#   3. wait for the rollout; then smoke-test the api (port-forward) and the public app URL
#   4. if the rollout or the smoke test fails: put the previously running images back and exit 1
#
# Reads from .env (locally) or the environment (CI): GCP_PROJECT, GCP_REGION, GAR_REPO, DATA_BUCKET
# Optional: API_IMAGE / FRONTEND_IMAGE  full image refs (skip the registry lookup)
#           API_GSA        default researchpulse-api-gke@<project>.iam.gserviceaccount.com (Pulumi output)
#           FRONTEND_IP    default: the static address researchpulse-frontend (Pulumi output)
#           HTTPS_IP       default: the global address researchpulse-https (Pulumi output); none = no HTTPS
#           APP_DOMAIN     default <HTTPS_IP with dashes>.sslip.io
#           GKE_CLUSTER    default researchpulse; SKIP_GET_CREDENTIALS=1 when kubectl is already configured (CI)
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

digest_of() { # <image:tag> -> <image>@sha256:...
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
# HTTPS (optional): the global static IP of the Ingress; the app's name is <ip with dashes>.sslip.io
HTTPS_IP="${HTTPS_IP:-$(gcloud compute addresses describe researchpulse-https --global \
  --project "$GCP_PROJECT" --format='value(address)' 2>/dev/null || true)}"
APP_DOMAIN="${APP_DOMAIN:-}"
if [ -z "$APP_DOMAIN" ] && [ -n "$HTTPS_IP" ]; then APP_DOMAIN="${HTTPS_IP//./-}.sslip.io"; fi
export APP_DOMAIN
export GEMINI_MODEL="${GEMINI_MODEL:-gemini-3.5-flash}" GOOGLE_CLOUD_LOCATION="${GOOGLE_CLOUD_LOCATION:-global}"
export DATA_BUCKET GCP_PROJECT
echo "api: $API_IMAGE"
echo "frontend: $FRONTEND_IMAGE"
echo "app: http://$FRONTEND_IP"
if [ -n "$APP_DOMAIN" ]; then echo "https: https://$APP_DOMAIN"
else echo "https: no global address researchpulse-https (pulumi up in src/deployment), plain HTTP only"; fi

if [ "${SKIP_GET_CREDENTIALS:-0}" != "1" ]; then
  gcloud container clusters get-credentials "${GKE_CLUSTER:-researchpulse}" --region "$GCP_REGION" --project "$GCP_PROJECT"
fi

# images running now, to roll back to if this deploy fails (empty on the very first deploy)
prev_image() { kubectl -n "$NS" get deployment "$1" -o jsonpath='{.spec.template.spec.containers[0].image}' 2>/dev/null || true; }
PREV_API="$(prev_image api)"; PREV_FRONTEND="$(prev_image frontend)"

# only these variables are substituted, so a literal $ elsewhere in the manifests stays untouched
VARS='${API_IMAGE} ${FRONTEND_IMAGE} ${API_GSA} ${FRONTEND_IP} ${DATA_BUCKET} ${GCP_PROJECT} ${GEMINI_MODEL} ${GOOGLE_CLOUD_LOCATION} ${APP_DOMAIN}'
MANIFESTS="namespace api frontend hpa"
if [ -n "$APP_DOMAIN" ]; then MANIFESTS="$MANIFESTS frontend-https"; fi
for f in $MANIFESTS; do envsubst "$VARS" < "src/deployment/k8s/$f.yaml"; echo "---"; done \
  | kubectl apply -f -

diagnose() { # what the failed rollout left behind, printed BEFORE the rollback removes it
  echo "== diagnostics"
  kubectl -n "$NS" get deployments,replicasets,pods,hpa -o wide || true
  kubectl -n "$NS" describe pods -l app=api | grep -E '^Name:|^Status:|^Node:|State:|Reason:|Exit Code:|Ready|Restart Count|Warning|Normal' || true
  kubectl -n "$NS" get events --sort-by=.lastTimestamp | tail -40 || true
  for p in $(kubectl -n "$NS" get pods -l app=api -o jsonpath='{.items[*].metadata.name}'); do
    echo "--- logs $p (last 40 lines)"; kubectl -n "$NS" logs "$p" --tail=40 || true
    echo "--- previous container of $p"; kubectl -n "$NS" logs "$p" --previous --tail=40 2>/dev/null || true
  done
}

rollback() {
  diagnose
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
kubectl -n "$NS" get deployments,pods,services,hpa -o wide
if [ -n "$APP_DOMAIN" ]; then kubectl -n "$NS" get ingress,managedcertificate || true; fi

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

# HTTPS is reported, not gated: the certificate needs 15-60 min after the first deploy, and the HTTP smoke test above
# already proved the release works
if [ -n "$APP_DOMAIN" ]; then
  CERT="$(kubectl -n "$NS" get managedcertificate frontend-cert -o jsonpath='{.status.certificateStatus}' 2>/dev/null || true)"
  echo "https: https://$APP_DOMAIN (certificate: ${CERT:-Provisioning})"
  if [ "$CERT" = "Active" ]; then
    if curl -sf -m 30 "https://$APP_DOMAIN/health" >/dev/null; then echo "https ok"
    else echo "WARNING: https://$APP_DOMAIN/health did not answer"; fi
  fi
fi
echo "deployed: http://$FRONTEND_IP"
