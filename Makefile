# ResearchPulse – common commands. Run `make help`.
export GIT_COMMIT := $(shell git rev-parse --short HEAD 2>/dev/null || echo unknown)
COMPOSE := docker compose
PIPELINE := ingestion preprocessing topic_model trends rag

.PHONY: help setup run pipeline app build logs evidence stop clean reset-data sample-data lock test local push-images pull-images run-gar gcs-push gcs-pull notebook test-local

help:            ## show this help
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  make %-12s %s\n", $$1, $$2}'

setup:           ## create .env from the template (edit it afterwards)
	@test -f .env || (cp .env.example .env && echo "created .env - add your API keys")
	@mkdir -p data/logs

run: setup       ## ONE COMMAND: build all images, run the pipeline end-to-end, start api + frontend
	$(COMPOSE) up --build -d
	@echo "waiting for the pipeline to finish (follow with: make logs) ..."
	@$(COMPOSE) wait $(PIPELINE) >/dev/null 2>&1 || true
	@$(COMPOSE) ps -a
	@echo "\nApp:      http://localhost:$${FRONTEND_PORT:-8080}\nAPI docs: http://localhost:8000/docs"

pipeline: setup  ## re-run only the data/model pipeline (new snapshot), keep the app running
	$(COMPOSE) up --build $(PIPELINE)
	$(COMPOSE) restart api

app: setup       ## start only chromadb + api + frontend on the existing data
	$(COMPOSE) up --build -d --no-deps chromadb api frontend

build:           ## build all images
	$(COMPOSE) build

logs:            ## follow logs of all containers
	$(COMPOSE) logs -f --tail=200

evidence:        ## save logs + outputs of the latest run into docs/evidence/ (commit this)
	bash scripts/collect_evidence.sh

stop:            ## stop everything
	$(COMPOSE) down

sample-data:     ## regenerate the synthetic sample (data/sample)
	python3 scripts/make_sample_data.py --days 49

reset-data:      ## delete generated data (keeps data/sample)
	rm -rf data/raw data/processed data/warehouse data/topics data/trends data/rag data/experiments data/chroma data/chroma_server data/logs

lock:            ## refresh uv.lock for every container
	for s in $(PIPELINE) api; do (cd services/$$s && uv lock); done

TESTED := ingestion preprocessing rag trends

test: setup      ## unit tests, run INSIDE the preprocessing / rag / trends containers (rebuilds them)
	$(COMPOSE) build $(TESTED)
	@for s in $(TESTED); do echo "== $s"; $(COMPOSE) run --rm --no-deps -T $s uv run --no-sync --with pytest pytest -q tests || exit 1; done

test-local:      ## same unit tests without Docker (each service in its own uv venv)
	@for s in $(TESTED); do echo "== $s"; (cd services/$s && uv run --locked --with pytest pytest -q tests) || exit 1; done

local:           ## run the pipeline without Docker (uv venvs), offline embeddings
	EMBEDDING_BACKEND=tfidf INGESTION_MODE=sample bash scripts/run_local.sh

# ---- GCP: Artifact Registry (container images) + Cloud Storage (data & model artifacts) ----
# Settings come from .env: GCP_PROJECT, GCP_REGION, GAR_REPO, GCS_BUCKET. See docs/architecture.md.
push-images:    ## build all 7 images and push them to Google Artifact Registry
	bash scripts/push_images.sh

pull-images:    ## pull all images from Google Artifact Registry
	bash scripts/compose_gar.sh pull

run-gar: setup    ## run pipeline + app from Artifact Registry images (no build on the VM)
	bash scripts/compose_gar.sh up -d --no-build

gcs-push:    ## upload versioned data + model artifacts (data/) to gs://$GCS_BUCKET/data
	bash scripts/sync_gcs.sh push

gcs-pull:    ## download versioned data + model artifacts from GCS into data/
	bash scripts/sync_gcs.sh pull

notebook:    ## open the EDA notebook (notebooks/eda.ipynb) in Jupyter
	cd notebooks && uv run --with jupyterlab --with pandas --with pyarrow --with matplotlib --with scikit-learn --with langdetect --with pyyaml jupyter lab eda.ipynb
