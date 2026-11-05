#!/usr/bin/env bash
# One-time setup to RUN the Vertex AI training pipeline in another project (one with training quota) while the data
# bucket, the images and the secrets stay in our project (GCP_PROJECT).
#
#   just setup-vertex-project          both parts (you are Owner of both projects)
#   just setup-vertex-project vertex   only the VERTEX_PROJECT part: run by that project's Owner; prints its number
#   just setup-vertex-project data     only the GCP_PROJECT part: run by our Owner (set VERTEX_PROJECT_NUMBER in .env
#                                      if you cannot read the other project)
#
#   VERTEX_PROJECT  (.env) project where the pipeline runs and is billed, e.g. a teammate's project
#   VERTEX_SA       (.env, optional) job identity; default trainer-sa@<VERTEX_PROJECT>, created here if missing
#
# What it grants (idempotent; re-running is safe):
#   in VERTEX_PROJECT  aiplatform API on; VERTEX_SA: Vertex AI User (pipeline tasks start custom jobs) + Log Writer
#                      -> needs Owner / Project IAM Admin there: if this part fails, ask that project's owner to run it
#   in GCP_PROJECT     VERTEX_SA: Storage Object Admin on the data bucket, Artifact Registry Reader on the repo,
#                      Secret Accessor on author-hash-salt (+ wandb-api-key if it exists);
#                      Vertex AI service agents of VERTEX_PROJECT: Artifact Registry Reader (they pull the images)
#                      -> needs Owner on GCP_PROJECT
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
: "${GCP_PROJECT:?set in .env}" "${GCP_REGION:?set in .env}" "${DATA_BUCKET:?set in .env}" "${VERTEX_PROJECT:?set VERTEX_PROJECT in .env}"
P="$GCP_PROJECT"; V="$VERTEX_PROJECT"; REPO="${GAR_REPO:-researchpulse}"
SA="${VERTEX_SA:-trainer-sa@${V}.iam.gserviceaccount.com}"
BUCKET="gs://$(echo "${DATA_BUCKET#gs://}" | cut -d/ -f1)"
PART="${1:-all}"
case "$PART" in all|vertex|data) ;; *) echo "usage: $0 [all|vertex|data]"; exit 2 ;; esac
VNUM="${VERTEX_PROJECT_NUMBER:-$(gcloud projects describe "$V" --format='value(projectNumber)' 2>/dev/null || true)}"
[ -n "$VNUM" ] || { echo "cannot read project $V: set VERTEX_PROJECT_NUMBER in .env (its Owner sees it with: just setup-vertex-project vertex)"; exit 1; }
echo "pipeline runs in $V (number $VNUM) as $SA; data $BUCKET, images $GCP_REGION/$REPO, secrets in $P"

if [ "$PART" != data ]; then
echo "== $V (needs Owner there)"
gcloud services enable aiplatform.googleapis.com --project="$V"
gcloud beta services identity create --service=aiplatform.googleapis.com --project="$V" >/dev/null 2>&1 || true
if ! gcloud iam service-accounts describe "$SA" --project="$V" >/dev/null 2>&1; then
  gcloud iam service-accounts create "${SA%%@*}" --project="$V" --display-name="ResearchPulse Vertex AI pipeline"
fi
for role in roles/aiplatform.user roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding "$V" --member="serviceAccount:$SA" --role="$role" --condition=None --quiet >/dev/null
done
echo "$V done. Project number for VERTEX_PROJECT_NUMBER: $VNUM"
fi
[ "$PART" = vertex ] && exit 0

echo "== $P"
gcloud storage buckets add-iam-policy-binding "$BUCKET" --member="serviceAccount:$SA" \
  --role=roles/storage.objectAdmin --quiet >/dev/null
for m in "serviceAccount:$SA" "serviceAccount:service-${VNUM}@gcp-sa-aiplatform.iam.gserviceaccount.com" \
         "serviceAccount:service-${VNUM}@gcp-sa-aiplatform-cc.iam.gserviceaccount.com"; do
  # the -cc (custom code) agent only exists after the first Vertex job in that project: a failure here is harmless,
  # run this script again after the first run if a step then fails with "permission denied ... artifactregistry"
  gcloud artifacts repositories add-iam-policy-binding "$REPO" --project="$P" --location="$GCP_REGION" \
    --member="$m" --role=roles/artifactregistry.reader --quiet >/dev/null 2>&1 \
    && echo "artifactregistry.reader -> $m" || echo "skipped (does not exist yet): $m"
done
for s in author-hash-salt wandb-api-key; do
  if gcloud secrets describe "$s" --project="$P" >/dev/null 2>&1; then
    gcloud secrets add-iam-policy-binding "$s" --project="$P" --member="serviceAccount:$SA" \
      --role=roles/secretmanager.secretAccessor --quiet >/dev/null && echo "secretAccessor $s -> $SA"
  else
    echo "secret $s not found in $P (skipped)"
  fi
done
echo
echo "done. IAM changes can take a few minutes. Then: just pipeline-vertex --a2 none --image-tag <pushed tag> --wait"
