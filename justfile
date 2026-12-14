# ResearchPulse – common commands (https://just.systems). Run `just` to list them.
# Install just: `sudo apt install just` (Ubuntu 24.04), `brew install just`, or `uv tool install rust-just`.

# just does not read .env itself: docker compose reads it (env_file -> container env vars, and ${...} substitution
# in the compose files) and the shell scripts source it explicitly, so .env values (API keys) are not exported
# into every recipe's shell. GIT_COMMIT is exported to all recipes; docker-compose.yml forwards it to the pipeline
# containers, which record it in each manifest (code_version.git_commit) to tie a data snapshot to the code.
set dotenv-load := false
set positional-arguments := false

export GIT_COMMIT := `git rev-parse --short HEAD 2>/dev/null || echo unknown`
compose := "docker compose"
pipeline := "ingestion preprocessing topic_model trends rag"
# `tested` = services whose tests/ folder is copied into their image (all Python services).
tested := "ingestion preprocessing topic_model rag trends api embedding_tuner"

# list all recipes
default:
    @just --list --unsorted

# create .env from the template (edit it afterwards)
setup:
    @test -f .env || (cp .env.example .env && echo "created .env - add your API keys")
    @mkdir -p data/logs data/kb/raw secrets

# `up --build -d` rebuilds only what changed (Docker layer cache: dependency layers are reused) and lets compose
# start services in depends_on order. `compose wait` blocks until the pipeline containers exit; `|| true` makes
# sure `ps -a` is printed even when a stage failed: a non-zero "Exited (n)" there points to `just logs <stage>`.

# ONE COMMAND: build all images, run the pipeline end-to-end, start api + frontend
run: setup
    {{compose}} up --build -d
    @echo "waiting for the pipeline to finish (follow with: just logs) ..."
    @{{compose}} wait {{pipeline}} >/dev/null 2>&1 || true
    @{{compose}} ps -a
    @printf "\nApp:      http://localhost:${FRONTEND_PORT:-8080}\nAPI docs: http://localhost:8000/docs\n"

# Runs the five stages in the foreground (compose also starts chromadb, which rag depends on); restarting api
# afterwards clears its in-memory caches so it serves the new snapshot right away. This is what the cron job runs.

# re-run only the data/model pipeline (new snapshot), keep the app running
pipeline: setup
    {{compose}} up --build {{pipeline}}
    {{compose}} restart api

# run preprocessing -> topic_model -> trends on Vertex AI Pipelines as trainer-sa (images: just push-images first)
# e.g. just pipeline-vertex --wait | --snapshot-id <sid> | --experiments | --compile-only | --help
pipeline-vertex *args:
    cd src/ml-workflow && uv run python pipeline.py {{args}}

# one-time IAM setup to run the Vertex AI pipeline in VERTEX_PROJECT (.env) with our bucket / images / secrets
setup-vertex-project *part:
    bash scripts/setup_vertex_project.sh {{part}}

# train ONE stage as a Vertex AI custom job on a pinned snapshot, as trainer-sa (images: just push-images first)
# e.g. just train-vertex --snapshot-id <sid> [--stage topic_model] [--wait] [--env TRENDS_EXPERIMENT=lstm-no-hf ...]
train-vertex *args:
    cd src/ml-workflow && uv run python submit_training.py {{args}}

# W&B experiments on one snapshot (local docker): baseline vs logreg with embargo vs LSTM without the HF input.
# Results: W&B group <sid> + data/experiments/trends_runs/; the served trends/<sid>/ is not touched.
# fine-tune the MiniLM retrieval encoder on the rag snapshot's papers (local docker, CPU, ~20 min; W&B run
# embedding_tune-<sid>, output models/embedding/<sid>/). Smoke run: EMBTUNE_MAX_TRAIN_PAIRS=2000 just tune-embedding <sid>
tune-embedding sid: setup
    COMPOSE_PROFILES=tuning {{compose}} build embedding_tuner
    COMPOSE_PROFILES=tuning {{compose}} run --rm --no-deps -e EMBTUNE_MAX_TRAIN_PAIRS -e EMBTUNE_MAX_EVAL_PAPERS -e EMBTUNE_EPOCHS embedding_tuner -m embtune.main --snapshot-id {{sid}}

# MS5: writes models/embedding/<sid>/onnx/ (+ parity check vs PyTorch, manifest entry) and pushes it to the bucket
# (DATA_BUCKET in .env); rag.embedding_model serves it. Truncation as trained (128 tokens) unless
# EMBTUNE_ONNX_MAX_LENGTH is set.
# export the fine-tuned MiniLM of tuning run <sid> to ONNX for rag + api (no retraining)
export-embedding-onnx sid: setup
    COMPOSE_PROFILES=tuning {{compose}} build embedding_tuner
    COMPOSE_PROFILES=tuning {{compose}} run --rm --no-deps -e EMBTUNE_ONNX_MAX_LENGTH embedding_tuner \
        -m embtune.main --export-onnx --snapshot-id {{sid}}

# copy the rag query encoder (rag.embedding_model) from the bucket into the api build context (push-images runs it)
stage-models:
    uv run --locked --project src/rag-indexer python scripts/stage_models.py

experiments sid: setup
    {{compose}} build trends
    {{compose}} run --rm --no-deps -e TRENDS_EXPERIMENT=baseline trends -m trends.main --snapshot-id {{sid}}
    {{compose}} run --rm --no-deps -e TRENDS_EXPERIMENT=logreg-embargo -e TRENDS_LOGREG_EMBARGO=1 trends -m trends.main --snapshot-id {{sid}}
    {{compose}} run --rm --no-deps -e TRENDS_EXPERIMENT=lstm-no-hf -e TRENDS_LSTM_USE_HF=0 trends -m trends.main --snapshot-id {{sid}}

# Count lag 7 / 14 / 30 days on one snapshot (docs/experiments.md, Experiment 5): the same data, with the engagement
# of the last 30 - L days hidden from every model (what a count lag of L days with the T-30 engagement refresh sees).
# Results: data/experiments/trends_runs/<sid>__lag<L>/backtest.json (+ W&B); the served trends/<sid>/ is not touched.
lag-ablation sid: setup
    {{compose}} build trends
    for L in 30 14 7; do {{compose}} run --rm --no-deps -e TRENDS_EXPERIMENT=lag$L -e TRENDS_COUNT_LAG_DAYS=$L trends -m trends.main --snapshot-id {{sid}}; done

# LSTM hyperparameter tuning: W&B sweep on train / validation (count trials), then tuned vs default evaluated ONCE on
# the test period. Results: W&B group tune-<sid> + data/experiments/lstm_tuning/<sid>/best.json. e.g. just tune <sid> 20
tune sid count="20": setup
    {{compose}} build trends
    {{compose}} run --rm --no-deps trends -m trends.tune --snapshot-id {{sid}} --count {{count}}

# --no-deps: do not (re)run the pipeline stages api depends on; useful after a VM reboot or for frontend debugging.

# start only chromadb + api + frontend on the existing data
app: setup
    {{compose}} up --build -d --no-deps chromadb api frontend

# ONE command for anyone who clones the repo (TF, reviewers): the app on the bundled demo snapshot (demo/data/),
# no GCS bucket, no credentials, no .env (docker-compose.demo.yml). First start ~5-10 min (images + paper index).
demo:
    bash scripts/demo.sh

# stop the demo (data-demo/ and the paper index are kept, so the next `just demo` starts in a minute)
demo-stop:
    docker compose -f docker-compose.demo.yml down

# stop the demo and delete its working copy and paper index (the next `just demo` starts from scratch)
demo-reset:
    docker compose -f docker-compose.demo.yml down -v
    rm -rf data-demo

# build all images
build:
    {{compose}} build

# follow logs of all containers (or one: just logs api)
logs *service:
    {{compose}} logs -f --tail=200 {{service}}

# save logs + outputs of the latest run into docs/evidence/ (commit this)
evidence:
    bash scripts/collect_evidence.sh

# stop everything
stop:
    {{compose}} down

# Debugging tip: the leading `-` on the first command lets the recipe continue if those containers are not running.

# delete the LOCAL generated data incl. the HN / arXiv "days done" state (keeps data/kb and data/external;
# afterwards run `just import-arxiv` again before the next pipeline). With DATA_BUCKET set, the
# next run pulls everything back from the bucket; to really start over also empty the bucket prefix
# (gcloud storage rm -r "$DATA_BUCKET/**").
reset-data:
    # files under data/ are written by containers as root, so delete them from a container too (no sudo needed)
    -{{compose}} stop chromadb api
    docker run --rm -v "$PWD/data:/data" python:3.12-slim sh -c 'cd /data && rm -rf raw processed warehouse topics trends rag experiments chroma chroma_server logs state'
    @echo "data reset - run: just pipeline"

# Needed after any dependency change in a pyproject.toml: the Dockerfiles run `uv sync --locked`, which fails the
# build on a stale lock. Commit the updated uv.lock files.

# refresh uv.lock for every container
lock:
    for s in {{pipeline}} api embedding_tuner; do (cd $(bash scripts/service_dir.sh $s) && uv lock); done

# Tests run in the same image and venv as production (`--no-sync` leaves the image's venv untouched, `--with pytest`
# adds pytest temporarily). --no-deps: no upstream stages, -T: no TTY (works under cron / CI).
# Exit code 5 = "no tests collected" and is accepted; any other failure stops the loop.

# unit tests INSIDE the containers (rebuilds them); filter with: just test -k confidence
test *args: setup
    {{compose}} build {{tested}}
    for s in {{tested}}; do echo "== $s"; {{compose}} run --rm --no-deps -T --entrypoint uv $s run --no-sync --with pytest pytest -q tests {{args}}; rc=$?; [ $rc -eq 0 ] || [ $rc -eq 5 ] || exit $rc; done

# same unit tests without Docker (each service in its own uv venv)
test-local *args:
    for s in {{tested}}; do echo "== $s"; (cd $(bash scripts/service_dir.sh $s) && uv run --locked --with pytest pytest -q tests {{args}}); rc=$?; [ $rc -eq 0 ] || [ $rc -eq 5 ] || exit $rc; done

# system smoke test against the RUNNING stack (after `just run` / `just app`)
smoke:
    bash scripts/smoke_test.sh

# Both import recipes pin preprocessing to the snapshot the importer just wrote (SNAPSHOT_ID=$(cat data/raw/LATEST)).

# ONE-OFF: import the arXiv history CSV (data/external/arxiv/history_v1/, else pulled from DATA_BUCKET) as a raw
# snapshot, mark 2023-09-01..2026-09-01 done for the nightly arXiv collector, and preprocess it into the
# warehouse. No API calls. Extra args go to the importer (e.g. just import-arxiv --force)
import-arxiv *args: setup
    {{compose}} build ingestion preprocessing
    {{compose}} run --rm --no-deps ingestion python -m ingestion.import_arxiv_history {{args}}
    {{compose}} run --rm --no-deps -e SNAPSHOT_ID=$(cat data/raw/LATEST) preprocessing

# one-off: import the Hugging Face Daily Papers backfill (scripts/huggingface/backfill.py) into raw/ +
# warehouse. No API calls. Extra args go to the importer (e.g. just import-huggingface --force)
import-huggingface *args: setup
    {{compose}} build ingestion preprocessing
    {{compose}} run --rm --no-deps ingestion python -m ingestion.import_huggingface_history {{args}}
    {{compose}} run --rm --no-deps -e SNAPSHOT_ID=$(cat data/raw/LATEST) preprocessing

# run the pipeline without Docker (uv venvs) on real API data; TF-IDF embeddings (no model download).
# needs network (the collectors call the APIs); rag uses an embedded ChromaDB in data/chroma
local:
    EMBEDDING_BACKEND=tfidf bash scripts/run_local.sh

# Two nightly schedulers would write the same bucket: use either this or `just deploy-nightly`, never both.

# LEGACY (MS2): VM cron running `just pipeline` nightly; replaced in MS3 by `just deploy-nightly`
schedule:
    bash scripts/install_cron.sh

# sample HN stories (kept AND rejected by the AI/ML filter) for hand labelling -> docs/hn_filter_sample.csv
eval-hn-sample days="3":
    cd src/data-collector && FASTEMBED_CACHE_PATH=$HOME/.cache/fastembed uv run python ../../scripts/eval_hn_filter.py sample --days {{days}} --out ../../docs/hn_filter_sample.csv

# precision / recall of the HN AI/ML filter on the labelled sample (fill the `label` column first)
eval-hn-score:
    cd src/data-collector && uv run python ../../scripts/eval_hn_filter.py score ../../docs/hn_filter_sample.csv

# Cloud access: these recipes run gcloud / docker on the host with the developer's own `gcloud auth login`.
# The only GCP resource the containers use is the Cloud Storage bucket, through the service-account key or the VM's
# service account (see docker-compose.yml); the optional Gemini call uses GEMINI_API_KEY from .env.
# No credentials are stored in the repo.

# ---- GCP: Artifact Registry (container images) + Cloud Storage (data & model artifacts) ----
# Settings come from .env: GCP_PROJECT, GCP_REGION, GAR_REPO, DATA_BUCKET. See scripts/README.md.

# build all 8 images and push them to Google Artifact Registry
push-images:
    bash scripts/push_images.sh

# which identity reaches the bucket and what it may do, WITHOUT a key file (ADC); add --read-only for api-sa
check-gcs *args: setup
    {{compose}} run --rm --no-deps -T -e GOOGLE_APPLICATION_CREDENTIALS= -v "$PWD/scripts:/app/scripts:ro" preprocessing /app/scripts/check_gcs_access.py {{args}}

# pull all images from Google Artifact Registry
pull-images:
    bash scripts/compose_gar.sh pull

# run pipeline + app from Artifact Registry images (no build on the VM)
run-gar: setup
    bash scripts/compose_gar.sh up -d --no-build

# ---- Cloud Run (MS3): the api as a serverless service, image from Docker Hub ----

# deploy / redeploy the api to Cloud Run (settings and the reasoning in scripts/deploy_api.sh); tag defaults to HEAD's sha
deploy-api *tag:
    bash scripts/deploy_api.sh {{tag}}

# deploy / redeploy the frontend to Cloud Run, proxying /api to the deployed api (scripts/deploy_frontend.sh)
deploy-frontend *tag:
    bash scripts/deploy_frontend.sh {{tag}}

# smoke test against the DEPLOYED api + frontend (URLs read from Cloud Run); same checks as `just smoke`,
# 120 s per request (cold start + Gemini)
smoke-cloud:
    set -a; . ./.env; set +a; SMOKE_TIMEOUT=120 \
    API_URL=$(gcloud run services describe researchpulse-api --project="$GCP_PROJECT" --region="$GCP_REGION" --format='value(status.url)') \
    APP_URL=$(gcloud run services describe researchpulse-frontend --project="$GCP_PROJECT" --region="$GCP_REGION" --format='value(status.url)') \
    bash scripts/smoke_test.sh

# last 20 api request / warning lines from Cloud Logging (Logs Explorer queries: docs/monitoring.md)
cloud-logs *args:
    set -a; . ./.env; set +a; gcloud logging read 'resource.type="cloud_run_revision" AND resource.labels.service_name="researchpulse-api" AND jsonPayload.stage="api"' --project="$GCP_PROJECT" --limit=20 --format='value(timestamp,severity,jsonPayload.message)' {{args}}

# Cloud Monitoring alerts (MS4): e-mail on api errors, stale data, model monitoring warnings and
# failing uptime checks; ALERT_EMAIL in .env (scripts/setup_alerts.sh, safe to re-run)
setup-alerts:
    bash scripts/setup_alerts.sh

# ---- Nightly data run (MS3): Cloud Scheduler -> Workflows -> Cloud Run Jobs ingestion, then preprocessing ----
# Training stays on demand (just pipeline-vertex). Details and required IAM: scripts/deploy_nightly.sh

# create / update the nightly jobs, workflow and schedule (image tag defaults to HEAD's sha; just push-images first)
deploy-nightly *tag:
    bash scripts/deploy_nightly.sh {{tag}}

# run the nightly workflow once now and wait for it (first test after deploy-nightly, or a manual catch-up)
nightly-run:
    set -a; . ./.env; set +a; gcloud workflows run researchpulse-nightly --project="$GCP_PROJECT" --location="$GCP_REGION"

# today's "Hot right now" list by hand (the nightly workflow does both steps): 1) fetch the last days of Hacker News
# stories and Hugging Face articles with today's points -> fresh/<id>/; 2) score them against the topics of the
# current trends snapshot -> hot/<id>/hot.json + hot/LATEST, which the api picks up within 5 minutes.
# --no-deps: only these two containers run (without it compose would run the whole pipeline first).
hot-fresh: setup
    {{compose}} build ingestion trends
    {{compose}} run --rm --no-deps ingestion python -m ingestion.fresh
    {{compose}} run --rm --no-deps trends -m trends.hot_fresh

# last runs of the nightly workflow and of the jobs (logs: Cloud Console -> Cloud Run -> Jobs -> <job> -> Logs)
nightly-status:
    set -a; . ./.env; set +a; gcloud workflows executions list researchpulse-nightly --project="$GCP_PROJECT" --location="$GCP_REGION" --limit=5
    set -a; . ./.env; set +a; for j in researchpulse-ingestion researchpulse-preprocessing researchpulse-hot; do gcloud run jobs executions list --job=$j --project="$GCP_PROJECT" --region="$GCP_REGION" --limit=3; done

# create the GCS bucket if needed and upload the local data/ to DATA_BUCKET (seeds the shared store once)
gcs-push:
    bash scripts/sync_gcs.sh push

# download everything in DATA_BUCKET into the local data/ (e.g. for the notebook)
gcs-pull:
    bash scripts/sync_gcs.sh pull

# open the EDA notebook (notebooks/eda.ipynb) in Jupyter; run the pipeline first (it reads data/)
notebook:
    cd notebooks && uv run --with jupyterlab --with pandas --with pyarrow --with matplotlib --with scikit-learn --with pyyaml jupyter lab eda.ipynb

# ---- MS4: lint + coverage (same commands as .github/workflows/ci.yml) ----

# lint Python (ruff, rules in ruff.toml) and the frontend JS (ESLint, rules in src/frontend-app/eslint.config.mjs)
lint:
    uvx ruff@0.8.4 check .
    cd src/frontend-app && npm install --no-audit --no-fund --silent && npx eslint .

# fix what ruff / ESLint can fix automatically, then run `just lint` again
lint-fix:
    uvx ruff@0.8.4 check . --fix
    cd src/frontend-app && npm install --no-audit --no-fund --silent && npx eslint . --fix

# api tests with a coverage report; fails below 50 % (the CI gate)
cov *args:
    cd src/api-service && uv run --locked --with pytest --with pytest-cov pytest -q tests --cov=api --cov-config=../../.coveragerc --cov-report=term-missing --cov-fail-under=50 {{args}}

# precompute the "why is it rising" explanations of the top topics for the current trends + rag snapshots
# (api/precompute.py; needs the Gemini settings of the api in .env, writes explanations/<sid>/ and pushes it).
# First try on 3 topics: EXPLANATIONS_TOP_N=3 just precompute-explanations
precompute-explanations: setup
    {{compose}} run --rm --no-deps -T -e CHROMA_HOST= -e EXPLANATIONS_TOP_N --entrypoint uv api run --no-sync python -m api.precompute

# frontend end-to-end tests (Playwright) on the tiny test snapshot: api + frontend container + Chromium (scripts/e2e.sh)
e2e *args:
    bash scripts/e2e.sh {{args}}
