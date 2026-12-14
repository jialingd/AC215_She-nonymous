#!/usr/bin/env bash
# Nightly DATA run on GCP (MS3): collect new posts and merge them into the warehouse, every night, serverless.
#
#     Cloud Scheduler researchpulse-nightly (cron, UTC)
#       -> Cloud Workflows researchpulse-nightly (scripts/nightly/workflow.yaml)
#            1. Cloud Run Job researchpulse-ingestion       ingestion image: new raw/<sid> + raw/LATEST, then state/
#            2. Cloud Run Job researchpulse-preprocessing   preprocessing image: raw/LATEST -> warehouse/posts.parquet
#            3. Cloud Run Job researchpulse-hot             trends image: fresh/LATEST (written by step 1) -> hot/LATEST,
#                                                           today's "Hot right now" list (may fail without failing the night)
#
# Training is NOT part of the nightly run: the Vertex AI pipeline (just pipeline-vertex) trains topic_model + trends on
# the warehouse when we choose to. This replaces the VM cron (`just schedule`) as THE nightly scheduler; run only one
# (two schedulers would write the same bucket). Remove the VM cron with:  crontab -l | grep -v researchpulse-nightly | crontab -
#
#   just deploy-nightly                 # create / update jobs + workflow + schedule (image tag = HEAD's short sha)
#   just deploy-nightly 0.3.0           # another image tag (must exist in Artifact Registry: just push-images)
#   just nightly-run                    # run the workflow once now and wait (first test, or a catch-up)
#   just nightly-status                 # last executions of the workflow and of the jobs
#
# Reads from .env: GCP_PROJECT, GCP_REGION, GAR_REPO, DATA_BUCKET. Optional:
#   TRAINER_SA      runtime identity of the jobs, the workflow and the scheduler call (default trainer-sa@<project>)
#   NIGHTLY_CRON    schedule in UTC (default "30 3 * * *" = 23:30 New York EDT / 22:30 EST, like the old VM cron)
#   SALT_SECRET     Secret Manager secret with AUTHOR_HASH_SALT (default author-hash-salt)
#   HF_TOKEN_SECRET Secret Manager secret with a Hugging Face token (optional; default: none, HF works without one)
#
# Who runs this: your own `gcloud auth login`, with rights to deploy Cloud Run jobs / Workflows / Scheduler, grant IAM
# roles, and act as TRAINER_SA (roles/iam.serviceAccountUser on it). Nothing secret is passed on the command line: the
# salt reaches the preprocessing job through Cloud Run's Secret Manager integration (--set-secrets).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
: "${GCP_PROJECT:?set in .env}" "${GCP_REGION:?set in .env}" "${DATA_BUCKET:?set in .env}"
P="$GCP_PROJECT"; R="$GCP_REGION"
TAG="${1:-${IMAGE_TAG:-$(git rev-parse --short HEAD)}}"
REGISTRY="${R}-docker.pkg.dev/${P}/${GAR_REPO:-researchpulse}"
SA="${TRAINER_SA:-trainer-sa@${P}.iam.gserviceaccount.com}"
CRON="${NIGHTLY_CRON:-30 3 * * *}"
SALT_SECRET="${SALT_SECRET:-author-hash-salt}"
NAME=researchpulse-nightly

for s in ingestion preprocessing trends; do
  gcloud artifacts docker images describe "$REGISTRY/$s:$TAG" --project="$P" >/dev/null 2>&1 \
    || { echo "image $REGISTRY/$s:$TAG not found: run just push-images on this commit, or pass an existing tag"; exit 1; }
done
echo "project $P  region $R  images $REGISTRY/{ingestion,preprocessing,trends}:$TAG  identity $SA  schedule '$CRON' UTC"

# 1) APIs (no-op when already enabled)
gcloud services enable run.googleapis.com workflows.googleapis.com cloudscheduler.googleapis.com \
  secretmanager.googleapis.com --project="$P"

# 2) IAM for TRAINER_SA (idempotent). Bucket read/write + Vertex AI User were granted when trainer-sa was created.
#    run.developer: the workflow starts the jobs and polls their executions (run.jobs.run + run.executions.get);
#    workflows.invoker: the scheduler call starts the workflow; logging.logWriter: workflow / job logs;
#    secretAccessor on the salt only (not project-wide).
for role in roles/run.developer roles/workflows.invoker roles/logging.logWriter; do
  gcloud projects add-iam-policy-binding "$P" --member="serviceAccount:$SA" --role="$role" \
    --condition=None --quiet >/dev/null
done
gcloud secrets add-iam-policy-binding "$SALT_SECRET" --project="$P" --member="serviceAccount:$SA" \
  --role=roles/secretmanager.secretAccessor --quiet >/dev/null
HF_SECRET_FLAG=()
if [ -n "${HF_TOKEN_SECRET:-}" ]; then
  gcloud secrets add-iam-policy-binding "$HF_TOKEN_SECRET" --project="$P" --member="serviceAccount:$SA" \
    --role=roles/secretmanager.secretAccessor --quiet >/dev/null
  HF_SECRET_FLAG=(--set-secrets="HF_TOKEN=${HF_TOKEN_SECRET}:latest")
fi

# 3) Cloud Run Jobs (`jobs deploy` creates or updates). Same images and environment as docker compose / Vertex AI:
#    every container pulls its inputs from DATA_BUCKET and pushes its outputs back. The filesystem of a Cloud Run job
#    is in memory, so --memory also covers the local cache (state + model for ingestion, warehouse for preprocessing).
#    --max-retries 0: a failed night is simply collected again the next night (its state was not pushed).
ENV="DATA_BUCKET=${DATA_BUCKET},GCP_PROJECT=${P},GIT_COMMIT=${TAG},IMAGE_VERSION=${TAG}"
gcloud run jobs deploy researchpulse-ingestion --project="$P" --region="$R" \
  --image="$REGISTRY/ingestion:$TAG" --service-account="$SA" \
  --tasks=1 --max-retries=0 --task-timeout=4h --cpu=2 --memory=4Gi \
  --set-env-vars="${ENV},INGESTION_MODE=auto,FASTEMBED_CACHE_PATH=/app/data/.model_cache" \
  ${HF_SECRET_FLAG[@]+"${HF_SECRET_FLAG[@]}"}  # (this form also works with macOS bash 3.2 + set -u when empty)
# preprocessing image: ENTRYPOINT docker-entrypoint.sh runs `python <args>`. REQUIRE_SECRETS=1: no salt -> fail, never
# fall back to the public dev salt (the salt arrives as the env var AUTHOR_HASH_SALT via --set-secrets).
gcloud run jobs deploy researchpulse-preprocessing --project="$P" --region="$R" \
  --image="$REGISTRY/preprocessing:$TAG" --service-account="$SA" --args="-m,preprocessing.main" \
  --tasks=1 --max-retries=0 --task-timeout=2h --cpu=2 --memory=8Gi \
  --set-env-vars="${ENV},REQUIRE_SECRETS=1" --set-secrets="AUTHOR_HASH_SALT=${SALT_SECRET}:latest"
# trends image, same ENTRYPOINT convention. No training here: it only scores the fresh feed against the topics of
# the served trends snapshot (trends/<sid>/hot_model.npz), about a minute. No secrets: authors are hashed in memory
# for the per-author limit and never written.
gcloud run jobs deploy researchpulse-hot --project="$P" --region="$R" \
  --image="$REGISTRY/trends:$TAG" --service-account="$SA" --args="-m,trends.hot_fresh" \
  --tasks=1 --max-retries=0 --task-timeout=30m --cpu=1 --memory=2Gi \
  --set-env-vars="${ENV}"

# 4) Workflow: ingestion, then preprocessing only if ingestion succeeded, then the hot list (failure only logged)
gcloud workflows deploy "$NAME" --project="$P" --location="$R" \
  --source=scripts/nightly/workflow.yaml --service-account="$SA"

# 5) Schedule: an authenticated POST to the Workflow Executions API (create the first time, update afterwards)
URI="https://workflowexecutions.googleapis.com/v1/projects/${P}/locations/${R}/workflows/${NAME}/executions"
VERB=create
gcloud scheduler jobs describe "$NAME" --project="$P" --location="$R" >/dev/null 2>&1 && VERB=update
gcloud scheduler jobs "$VERB" http "$NAME" --project="$P" --location="$R" \
  --schedule="$CRON" --time-zone=UTC --uri="$URI" --http-method=POST --message-body='{}' \
  --oauth-service-account-email="$SA" --oauth-token-scope=https://www.googleapis.com/auth/cloud-platform

echo
echo "deployed. test it now:  just nightly-run      status:  just nightly-status"
echo "pause / resume:          gcloud scheduler jobs pause|resume $NAME --location=$R --project=$P"
