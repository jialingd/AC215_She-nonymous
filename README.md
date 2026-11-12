# ResearchPulse: Early Detection of Emerging AI/ML Research Trends

**AC215 Milestone 3: Integration and Deployment** · Haoyang Yu, Esther Li, Bernice Yuan, Jialing Deng

ResearchPulse collects public AI/ML activity from Hacker News, arXiv and Hugging Face. It groups the documents into
semantic topics and ranks the topics that are small now but likely to grow, using an LSTM trained on every topic's
daily history. Each trend is explained with evidence retrieved from a knowledge base of NeurIPS, ICML and ICLR papers
and summarized by Gemini.

MS2 delivered a reproducible, containerized pipeline on one VM. **MS3 turns it into a running system on GCP**:
experiments are tracked in W&B, training and the ML pipeline run on Vertex AI, the API is served by Cloud Run, and
production behavior is visible in Cloud Logging.

**Live API:** `https://researchpulse-api-128092105334.us-east1.run.app` (public, read-only) · Swagger: `https://researchpulse-api-128092105334.us-east1.run.app/docs`

```mermaid
flowchart LR
  subgraph nightly["Nightly data run (Cloud Scheduler → Workflows → Cloud Run Jobs)"]
    ING["ingestion"] --> PRE["preprocessing"]
  end
  subgraph vertex["Vertex AI"]
    PIPE["Pipelines (KFP):<br/>preprocessing → topic_model → trends"]
    JOB["Custom job:<br/>one training stage"]
  end
  GCS[("GCS bucket<br/>versioned snapshots<br/>+ model artifacts")]
  AR[("Artifact Registry<br/>container images")]
  WB["Weights & Biases<br/>params · loss · precision@5 · LSTM weights"]
  RUN["Cloud Run<br/>researchpulse-api (FastAPI)"]
  GEM["Gemini on Vertex AI"]
  LOG["Cloud Logging<br/>+ Cloud Run metrics"]
  U(("user / TF"))

  PRE --> GCS
  AR --> PIPE & JOB & RUN
  GCS <--> PIPE & JOB
  PIPE & JOB --> WB
  GCS --> RUN
  RUN --> GEM
  RUN --> LOG
  U -->|HTTPS| RUN
```

Every component reads and writes the same GCS bucket, and every stage writes a versioned snapshot
`<stage>/<snapshot_id>/` with a `manifest.json` (§10). That bucket ties the pieces together: the nightly jobs write
new data, Vertex AI trains on a pinned snapshot, and Cloud Run serves the latest one without a restart.

---

## Contents

- [MS3 at a glance: requirement → where](#ms3-at-a-glance-requirement--where)
- [Changes from Milestone 2](#changes-from-milestone-2)
- [1. Reproduce training: W&B + Vertex AI custom job](#1-reproduce-training-wb--vertex-ai-custom-job)
- [2. Run the ML pipeline on Vertex AI Pipelines](#2-run-the-ml-pipeline-on-vertex-ai-pipelines)
- [3. Deploy the API to Cloud Run](#3-deploy-the-api-to-cloud-run)
- [4. Use the API: endpoints and example calls](#4-use-the-api-endpoints-and-example-calls)
- [5. Monitoring and logs](#5-monitoring-and-logs)
- [6. Tests](#6-tests)
- [7. Evidence: screenshots](#7-evidence-screenshots)
- [8. Repository layout](#8-repository-layout) · [9. Local quick start](#9-local-quick-start-docker-compose) ·
  [10. Data versioning](#10-data-versioning) · [11. Models](#11-models-and-experiments) · [12. RAG](#12-rag-pipeline-llm-track) ·
  [13. Responsible data use](#13-responsible-data-use)

## MS3 at a glance: requirement → where

| MS3 requirement | What we built | Code | Evidence |
|---|---|---|---|
| Experiment tracking | W&B in `topic_model` and `trends`: params, snapshot id, git sha, LSTM loss per epoch, precision@5 of every scorer, LSTM weights as a model artifact | `src/shared/rp_common/tracking.py` | [W&B loss](docs/evidence/screenshots/ms3_wandb_lstm_loss.png), [precision@5 export](docs/evidence/screenshots/ms3_wandb_precision_at_5.csv) |
| Serverless training on Vertex AI | one training stage as a Vertex AI custom job on a pinned snapshot | `src/ml-workflow/submit_training.py`, `just train-vertex` | [custom job](docs/evidence/screenshots/vertex-custom-job.png) |
| Fine-tuning | the MiniLM retrieval encoder fine-tuned on our paper knowledge base (contrastive, title → abstract), recall@k before vs after on a time-ordered held-out set, as a Vertex AI custom job | `src/embedding-tuner/`, `just train-vertex --stage embedding` | [W&B run](docs/evidence/screenshots/ms3_wandb_embedding_tune.png) |
| Multi-GPU / distributed | not applicable, see [§1](#why-no-multi-gpu-training) | – | – |
| Serverless deployment | the FastAPI api on Cloud Run, public, scale to zero | `scripts/deploy_api.sh`, `just deploy-api` | [deploy](docs/evidence/screenshots/ms3_cloud_run_deploy.png), [console](docs/evidence/screenshots/ms3_cloud_run_console.png), [public](docs/evidence/screenshots/ms3_cloud_run_public.png) |
| ML workflow on Vertex AI | KFP pipeline: resolve snapshot → preprocessing → topic model → trends | `src/ml-workflow/pipeline.py`, `just pipeline-vertex` | [pipeline DAG](docs/evidence/screenshots/pipeline-DAG.png) |
| Production monitoring | Cloud Logging (structured WARNINGs for stale data and LLM failures), data freshness in `/api/meta`, Cloud Run request / latency / error metrics | `src/api-service/api/main.py` | [logs](docs/evidence/screenshots/ms3_cloud_logging.png), [metrics](docs/evidence/screenshots/ms3_cloud_run_metrics.png) |
| Working API, documented and tested | 7 endpoints, Swagger, unit + integration + system tests, smoke test against the deployed URL | `src/api-service/` | [curl](docs/evidence/screenshots/ms3_cloud_run_curl.png), [explain with Gemini](docs/evidence/screenshots/ms3_cloud_run_explain_gemini.png) |

## Changes from Milestone 2

**New in MS3**

| Area | Change | Where |
|---|---|---|
| Training | **W&B experiment tracking** in `topic_model` and `trends`; without `WANDB_API_KEY` the stages behave exactly as in MS2 (`experiments/*.jsonl` only) | `rp_common/tracking.py`, [docs/experiments.md](docs/experiments.md#experiment-2b-ms3-tracked-with-wb-two-ablations) |
| Training | **Vertex AI custom job** for one stage on a pinned snapshot, as `trainer-sa`, W&B key read from Secret Manager | `src/ml-workflow/submit_training.py` |
| Training | LSTM weights saved to `trends/<sid>/lstm.npz` and as a W&B artifact | `src/trend-scoring/` |
| Training | **Fine-tuning of the retrieval encoder** (`all-MiniLM-L6-v2`) on the NeurIPS / ICML / ICLR knowledge base: in-batch-negatives loss on (title or keyword query, abstract) pairs, time-ordered split, recall@1/5/10 and MRR before vs after; W&B run + model artifact; `models/embedding/<sid>/` in the bucket | `src/embedding-tuner/`, [§1](#fine-tune-the-retrieval-encoder) |
| Training | Two ablations tracked in W&B: logreg with a 7-day embargo, LSTM without the Hugging Face input | `just experiments <sid>` |
| Training | <!-- TODO: keep this row only if m3/a-lstm-tuning is merged --> LSTM hyperparameter sweep (W&B) on a time-ordered train / validation split with embargo | `just tune <sid>` |
| Pipeline | **Vertex AI Pipelines (KFP v2)**: preprocessing → topic_model → trends, same images as docker compose, runs in the project with GPU / CPU quota (`VERTEX_PROJECT`) | `src/ml-workflow/pipeline.py`, `scripts/setup_vertex_project.sh` |
| Pipeline | Nightly data collection moved from VM cron to **Cloud Scheduler → Workflows → Cloud Run Jobs** (ingestion → preprocessing) | `scripts/deploy_nightly.sh`, `just deploy-nightly` |
| Deployment | **API on Cloud Run** (public, read-only, scale to zero); same image as docker compose, only the environment differs | `scripts/deploy_api.sh` |
| Deployment | The rag stage exports a file-based Chroma index `rag/<sid>/chroma/` to the bucket, so Cloud Run needs no Chroma server | `src/rag-indexer/rag/main.py` (`export_embedded`) |
| Deployment | MiniLM baked into the api image (no model download on a cold start) | `src/api-service/Dockerfile` |
| Deployment | No key files on GCP: Cloud Run, Vertex AI and the jobs use attached service accounts (ADC) | `rp_common/remote.py` |
| LLM | **Gemini for real**: `gemini-3.5-flash` on Vertex AI (location `global`) through the service account; on any LLM error the endpoint returns the template answer with `llm_error` instead of a 500 | `api/main.py` (`llm_backend`, `generate`, `explain`) |
| Monitoring | Data freshness in `/api/meta` (snapshot age, stale flag, data_until, warehouse vs served snapshot), logged as WARNING when stale | `api/main.py` (`freshness`) |
| API | Public watchlist is read-only (`WATCHLIST_WRITE` unset), the frontend disables the button | `api/main.py`, `src/frontend-app/` |
| API | Endpoint documentation with formats and examples; regression tests for the Gemini fallback, the Vertex path and the embedded index | `src/api-service/README.md`, `tests/test_api.py` |

**Fixed since MS2**

- Hacker News starts on a fixed `start_date: 2023-09-01` like arXiv, which closes the 47-day gap that created fake growth labels.
- Ingestion pushes `state/` only after `raw/<sid>` reached the bucket, so a failed run never marks days done.
- `api` caches at most one snapshot (`lru_cache(maxsize=1)`) and deletes older embedded indexes, which prevents an out-of-memory error on a long-lived Cloud Run instance.
- The rag fingerprint includes the rag code version, so a code change rebuilds the index.
- Container images are pushed with the real git sha as a tag, and `.dockerignore` keeps `.env`, `secrets/` and `data/` out of the build context.

**Unchanged:** the data sources, the topic model, the LSTM and the backtest (§11), data versioning (§10), and the
local `just run` workflow (§9).

## 1. Reproduce training: W&B + Vertex AI custom job

### One-time setup

```bash
cp .env.example .env            # or: just setup
# .env: GCP_PROJECT, GCP_REGION, GAR_REPO, DATA_BUCKET; WANDB_PROJECT / WANDB_ENTITY (team)
# Vertex AI quota in another project? also VERTEX_PROJECT / VERTEX_REGION / VERTEX_A2=none
just setup-vertex-project       # creates trainer-sa and grants it the bucket, the images and the secrets
printf %s "$WANDB_API_KEY" | gcloud secrets create wandb-api-key --data-file=-   # W&B key for Vertex AI jobs
```

The W&B key never goes into the job spec, an image or git. The job receives only the secret's resource name
(`WANDB_API_KEY_SECRET`) and reads the key with its own identity (`trainer-sa` needs
`roles/secretmanager.secretAccessor`). Without the secret the job still runs and only writes `experiments/*.jsonl`.

### Train locally with W&B

```bash
# WANDB_API_KEY in .env, then e.g. the three tracked runs of Experiment 2b on one snapshot:
just experiments 20261023T064636Z-158194
```

Each run is one W&B run named `<stage>-<snapshot_id>`, and all stages of one snapshot share a W&B group. Each run logs
the `configs/pipeline.yaml` parameters, the snapshot id, the git sha, the image version, the LSTM loss per epoch, the
precision@5 of every scorer and `lstm.npz` as a model artifact.

### Train on Vertex AI (custom job)

```bash
just push-images                                             # images tagged :<git sha> in Artifact Registry
just train-vertex --snapshot-id 20261023T064636Z-158194 --wait                 # trends (LSTM + baselines)
just train-vertex --stage topic_model --snapshot-id <sid> --wait               # topic model
just train-vertex --snapshot-id <sid> --env TRENDS_EXPERIMENT=lstm-no-hf --env TRENDS_LSTM_USE_HF=0   # an ablation
```

| Job setting | Value | Why |
|---|---|---|
| image | `<region>-docker.pkg.dev/<project>/<repo>/<stage>:<git sha>` | the image tag pins the code; `configs/pipeline.yaml` is baked in |
| args | `-m <stage>.main --snapshot-id <sid>` | the snapshot id pins the input data (manifests) |
| machine | `e2-standard-4` (trends), `e2-highmem-4` (topic_model), CPU only | see below |
| identity | `trainer-sa` (bucket read/write, Vertex AI user, the W&B secret) | no key file |
| env | `DATA_BUCKET`, `GIT_COMMIT`, `WANDB_PROJECT`, `WANDB_TAGS=vertex-custom-job`, `WANDB_API_KEY_SECRET` | `--env KEY=VALUE` adds more; secrets are refused |

A run is reproducible from three things: the **image tag**, which pins the code and the config; the **snapshot id**,
which pins the data; and the **seed** (42), which is set in `configs/pipeline.yaml`. The stage pulls its inputs from
the bucket and pushes `trends/<sid>/` back, exactly as a local run does.

### Fine-tune the retrieval encoder

`/explain` retrieves papers with the generic `all-MiniLM-L6-v2` encoder before Gemini writes the explanation, so
retrieval quality bounds explanation quality. `src/embedding-tuner` fine-tunes that encoder on our own knowledge base
(26,850 NeurIPS / ICML / ICLR papers from the rag snapshot) without any labels: every paper gives one (query, abstract)
pair, where the query is the title or, for half of the pairs, a keyword list made from the title (the api queries the
index with a topic's keywords, not with a sentence). The loss is the in-batch-negatives contrastive loss
(MultipleNegativesRankingLoss / InfoNCE, batch 32, AdamW 2e-5, 1 epoch, 22M parameters). The split is time-ordered
like the rest of the project: train on papers up to 2024, evaluate on 2025+ papers, where every held-out query must
find its own abstract among 3,000 held-out abstracts (recall@1 / @5 / @10, MRR), measured with the base model first
and with the fine-tuned model after. Result on snapshot `20261023T064636Z-158194` (one epoch, 15.6 min on
e2-standard-8): keyword-query recall@1 **0.689 → 0.778**, recall@5 0.843 → 0.897; title-query recall@1 0.789 → 0.862.

```bash
just train-vertex --stage embedding --snapshot-id <rag sid> --wait       # Vertex AI custom job (e2-standard-8, ~25 min)
just tune-embedding <rag sid>                                            # same thing locally in docker
EMBTUNE_MAX_TRAIN_PAIRS=2000 EMBTUNE_MAX_EVAL_PAPERS=500 just tune-embedding <sid>   # 2-minute smoke run
```

Outputs: `models/embedding/<sid>/minilm-ft/` (the model), `metrics.json` and a manifest whose parent is the rag
snapshot, pushed to the bucket; the W&B run `embedding_tune-<sid>` has the loss per step, a before / after table and
the model as an artifact. Parameters: `configs/pipeline.yaml` → `embedding_tune`, overridable with `EMBTUNE_<NAME>`.
Results: [docs/experiments.md](docs/experiments.md#experiment-4-ms3-fine-tuning-the-retrieval-encoder). The rag and
api stages still serve the base model through fastembed (ONNX); switching them to the fine-tuned weights needs an
ONNX export and an index rebuild, which is the next step.

### Why no multi-GPU training

The LSTM has 32 hidden units and about 270k training windows. On 4 CPUs one epoch takes seconds and a full run takes
about 10 minutes, so data-parallel training across GPUs would mostly add communication overhead. The most expensive
step is the topic model's embedding of 280k posts. It is handled by caching embeddings by `post_id` and by fitting on a
50k sample (see [docs/experiments.md](docs/experiments.md)), not by more devices. The Vertex pipeline can still put
the topic model on an A100 (`--a2 topic-model`) when that quota exists.

## 2. Run the ML pipeline on Vertex AI Pipelines

```
resolve-snapshot → preprocessing → topic-model → trends
```

```bash
just push-images                                   # once per code change
just pipeline-vertex --compile-only                # writes researchpulse_pipeline.yaml, no GCP call
just pipeline-vertex --wait                        # submit and wait; image tag = current git sha
just pipeline-vertex --snapshot-id <sid> --wait    # pin a data version
```

Each step runs the same image and entrypoint as `docker compose`. The steps hand data to each other through the
bucket, and one snapshot id is passed to every step. KFP caching is off, because KFP cannot see the bucket.
`VERTEX_A2` sets the machine family: `all` uses 1×A100 for every step, `topic-model` uses the A100 for that step only,
and `none` uses E2/N1 CPUs. If the quota is in another project, the pipeline runs there while the data, the images
and the secrets stay in `GCP_PROJECT`. Details: [src/ml-workflow/README.md](src/ml-workflow/README.md).

**Data collection** is not part of the training pipeline. It runs every night as Cloud Run Jobs:

```bash
just deploy-nightly      # Cloud Scheduler → Workflows → Cloud Run Jobs: ingestion, then preprocessing
just nightly-run         # run it once now
just nightly-status      # last executions of the workflow and both jobs
```

Exactly one nightly scheduler may write the bucket. The MS2 VM cron (`just schedule`) is legacy and must stay off.

## 3. Deploy the API to Cloud Run

```bash
just push-images                 # api image to Artifact Registry, tagged :<git sha>
just deploy-api                  # gcloud run deploy researchpulse-api ... (prints the URL)
just deploy-api <tag>            # redeploy a specific image tag (e.g. roll back)
```

Redeploying means running the same two commands. Cloud Run keeps the previous revisions, so a rollback is either
`just deploy-api <old tag>` or moving traffic back to an older revision in the console.

**Configuration** (all in [scripts/deploy_api.sh](scripts/deploy_api.sh), read from `.env`):

| Setting | Value | Why |
|---|---|---|
| service / region | `researchpulse-api` / `GCP_REGION` (`us-east1`) | same region as the bucket |
| image | `<region>-docker.pkg.dev/<project>/<repo>/api:<tag>` (or Docker Hub with `DOCKERHUB_ORG`) | |
| service account | `API_SA` (default: the team's data service account) | reads the bucket and calls Gemini through ADC; no key file in the service |
| access | `--allow-unauthenticated` (`API_PUBLIC=true`) | the teaching staff can call it; write endpoints stay off (`WATCHLIST_WRITE` unset) |
| resources | `--cpu 2 --memory 4Gi --concurrency 4 --timeout 300` | the api holds the warehouse, the Chroma index and MiniLM in memory; `/explain` waits on retrieval + Gemini |
| scaling | `--min-instances 0 --max-instances 2` | no cost while idle; a cold start downloads the snapshot (30–60 s) |
| env | `DATA_BUCKET`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=global`, `GEMINI_MODEL=gemini-3.5-flash` | `CHROMA_HOST` unset → the api opens the file-based index `rag/<sid>/chroma/` |
| port | not set | uvicorn reads `$PORT` (8080 on Cloud Run) |

New data reaches the service without a redeploy: the api checks each stage's `LATEST` pointer in the bucket at most
once a minute.

**Prerequisites (once).** The runtime service account needs `roles/storage.objectViewer`, `roles/aiplatform.user` and
`roles/serviceusage.serviceUsageConsumer`. The account that deploys needs `roles/iam.serviceAccountUser` on it. Full
table of the differences between docker compose and Cloud Run:
[src/api-service/README.md](src/api-service/README.md#cloud-run-ms3).

## 4. Use the API: endpoints and example calls

Interactive docs (Swagger): `https://researchpulse-api-128092105334.us-east1.run.app/docs`. All responses are JSON. Predictions are **batch**: the
pipeline writes `trends.json` (the LSTM's P(grow) per topic), and the api serves the latest snapshot, so a request
never runs the trend model. `/explain` does call the retriever and Gemini live.

| Method | Path | Parameters | Returns (main fields) |
|---|---|---|---|
| GET | `/health` | – | `{"status": "ok", "trends_snapshot": "<sid>", "watchlist_writable": false}` |
| GET | `/api/meta` | – | per stage `{snapshot_id, created_at, metrics, code_version}` + `freshness` |
| GET | `/api/trends` | `limit` 1–100 (default 10) | `{"asof", "ranked_by": "lstm", "topics": [{"rank", "topic_id", "label", "keywords", "confidence", "volume_7d", "growth_wow", "sparkline_28d", ...}]}` |
| GET | `/api/topics/{id}` | path `id` (int) | `{"topic", "trend", "daily": [{"day", "posts", "hn", "arxiv", "hf"}], "representative_posts", "recent_posts", "related_topics"}`; 404 for an unknown id |
| GET | `/api/topics/{id}/explain` | `k` papers (default 5) | `{"query", "explanation", "llm": "<model>" or null, "llm_error"?, "evidence": [{"similarity", "title", "venue", "year", "url", "text"}]}` |
| GET | `/api/search` | `q` (≥ 3 chars), `k` 1–20 | `{"query", "results": [same shape as evidence]}`; 422 on bad parameters |
| GET / POST / DELETE | `/api/watchlist[/{id}]` | path `id` | `{"topic_ids": [...]}`; POST / DELETE return **403** on the public deployment |

Errors: `503 No '<stage>' data yet` before the first pipeline run; `404` for an unknown topic; `422` for invalid
parameters. An LLM failure never returns a 500: the response carries the template text and `llm_error`.

```bash
API=https://researchpulse-api-128092105334.us-east1.run.app
curl -s $API/health
curl -s "$API/api/trends?limit=3" | python3 -m json.tool | head -40
curl -s "$API/api/meta" | python3 -c "import json,sys; print(json.load(sys.stdin)['freshness'])"
TOP=$(curl -s "$API/api/trends?limit=1" | python3 -c "import json,sys; print(json.load(sys.stdin)['topics'][0]['topic_id'])")
curl -s $API/api/topics/$TOP | python3 -m json.tool | head -30
curl -s "$API/api/topics/$TOP/explain?k=3" | python3 -m json.tool
curl -s "$API/api/search?q=diffusion+language+models&k=3"
```

Example response of `/api/search` (shortened):

```json
{"query": "diffusion language models",
 "results": [{"similarity": 0.71, "title": "Diffusion-LM Improves Controllable Text Generation",
              "venue": "NeurIPS", "year": 2022, "url": "https://...", "text": "..."}]}
```

Every endpoint, parameter and configuration variable is documented in
[src/api-service/README.md](src/api-service/README.md).

## 5. Monitoring and logs

| What | How | Where to look |
|---|---|---|
| Requests, latency, 5xx, instances, memory | Cloud Run built-in metrics | Cloud Console → Cloud Run → `researchpulse-api` → **Metrics** |
| Application logs (stdout / stderr of the api) | collected automatically by Cloud Run into Cloud Logging | Cloud Run → `researchpulse-api` → **Logs**, or Logs Explorer (queries below) |
| Data freshness | `/api/meta` → `freshness`: age of the served snapshot, `stale` if older than `STALE_AFTER_HOURS` (36 h), `data_until`, and whether the warehouse is newer than the served snapshot (a nightly run failed halfway) | `curl $API/api/meta`; a WARNING log line when stale |
| LLM failures | every Gemini error (quota, credentials, outage) is logged as a WARNING with the exception type, and the response carries `llm_error` | Logs Explorer |
| Bucket unreachable | WARNING `could not refresh <stage>/LATEST from the bucket` (the api keeps serving the cached snapshot) | Logs Explorer |
| Nightly data run | Workflows + Cloud Run Jobs executions | `just nightly-status`; Cloud Run → Jobs → `<job>` → Logs |
| Training runs | W&B (loss, precision@5), Vertex AI job / pipeline state and logs | W&B project `researchpulse`; Vertex AI → Training / Pipelines |

**Logs Explorer queries:**

```
resource.type="cloud_run_revision" AND resource.labels.service_name="researchpulse-api"
resource.type="cloud_run_revision" AND resource.labels.service_name="researchpulse-api" AND severity>=WARNING
resource.type="cloud_run_revision" AND resource.labels.service_name="researchpulse-api" AND "LLM explanation failed"
resource.type="cloud_run_revision" AND resource.labels.service_name="researchpulse-api" AND "data is stale"
```

From a terminal:

```bash
gcloud run services logs read researchpulse-api --region us-east1 --limit 50
```

**Logs** (Cloud Run → researchpulse-api → Logs): one line per request with method, status (200 / 404), size and latency, plus the api's own lines, e.g. the `data is stale` and `warehouse ... newer` WARNINGs from the freshness check.

![Cloud Run logs](docs/evidence/screenshots/ms3_cloud_logging.png)

**Metrics** (Cloud Run → researchpulse-api → Metrics): request count split by status class (2xx / 4xx) and latency percentiles. The ~22 s point is a cold start (scale to zero: the first request downloads the snapshot).

![Cloud Run metrics](docs/evidence/screenshots/ms3_cloud_run_metrics.png)

## 6. Tests

| Type | What | Run |
|---|---|---|
| unit | one function on in-memory inputs, in every container (`src/*/tests/`) | `just test` (inside the images) or `just test-local` (uv venvs) |
| integration | several parts together: files on disk, a bucket stand-in, the embedded Chroma index | `just test -m integration` |
| system | the REST API over a full tiny snapshot (dashboard → detail → explain → watchlist) | `just test -m system` |
| pipeline | the KFP pipeline compiles | `cd src/ml-workflow && uv run pytest -q` |
| smoke (deployed) | every endpoint of the running service answers with the right shape | `API_URL=https://researchpulse-api-128092105334.us-east1.run.app bash scripts/smoke_test.sh` |

The smoke test also checks the frontend at `APP_URL`, which defaults to `localhost:8080`. The frontend is not
deployed to Cloud Run in MS3, so against Cloud Run only the `api ...` lines are expected to pass.

The api tests never reach the bucket or Gemini. They cover the Gemini fallback (a failed call returns the template
answer, not a 500), the Vertex AI path (ADC, global and regional endpoints), the embedded Chroma index used on Cloud
Run, the read-only watchlist and the freshness checks.

## 7. Evidence: screenshots

All screenshots are in [docs/evidence/screenshots/](docs/evidence/screenshots/).

| Shows | File |
|---|---|
| W&B: LSTM training loss per epoch (baseline vs ablations) | [ms3_wandb_lstm_loss.png](docs/evidence/screenshots/ms3_wandb_lstm_loss.png) |
| W&B: precision@5 of every scorer, exported | [ms3_wandb_precision_at_5.csv](docs/evidence/screenshots/ms3_wandb_precision_at_5.csv) |
| Vertex AI custom job | [vertex-custom-job.png](docs/evidence/screenshots/vertex-custom-job.png) |
| W&B: fine-tuning of the retrieval encoder (loss, recall@k before / after) | [ms3_wandb_embedding_tune.png](docs/evidence/screenshots/ms3_wandb_embedding_tune.png) |
| Vertex AI Pipelines run graph | [pipeline-DAG.png](docs/evidence/screenshots/pipeline-DAG.png) |
| Cloud Run deploy output | [ms3_cloud_run_deploy.png](docs/evidence/screenshots/ms3_cloud_run_deploy.png) |
| Cloud Run service in the console | [ms3_cloud_run_console.png](docs/evidence/screenshots/ms3_cloud_run_console.png) |
| Public access (`allUsers` → `run.invoker`) | [ms3_cloud_run_public.png](docs/evidence/screenshots/ms3_cloud_run_public.png) |
| **`curl` against the deployed service** | [ms3_cloud_run_curl.png](docs/evidence/screenshots/ms3_cloud_run_curl.png) |
| `/explain` answered by Gemini on Vertex AI | [ms3_cloud_run_explain_gemini.png](docs/evidence/screenshots/ms3_cloud_run_explain_gemini.png) |
| `/api/search` on Cloud Run | [1](docs/evidence/screenshots/ms3_cloud_run_search1.png) · [2](docs/evidence/screenshots/ms3_cloud_run_search2.png) · [3](docs/evidence/screenshots/ms3_cloud_run_search3.png) |
| rag stage exporting the embedded index | [ms3_rag_export_log.png](docs/evidence/screenshots/ms3_rag_export_log.png) |
| Cloud Logging: request log lines + freshness WARNINGs | [ms3_cloud_logging.png](docs/evidence/screenshots/ms3_cloud_logging.png) |
| Cloud Run metrics: request count by status, latency percentiles | [ms3_cloud_run_metrics.png](docs/evidence/screenshots/ms3_cloud_run_metrics.png) |
| MS2: app, Swagger, VM, bucket, Artifact Registry | `01_…` – `08_…` in the same folder |

<!-- TODO: W&B sweep screenshot if m3/a-lstm-tuning is merged -->

![W&B: LSTM training loss per epoch](docs/evidence/screenshots/ms3_wandb_lstm_loss.png)

![curl against the Cloud Run service](docs/evidence/screenshots/ms3_cloud_run_curl.png)

---

*Sections 8–13 describe the system itself; they are carried over from MS2 and updated where MS3 changed something.*

## 8. Repository layout

The `src/` folders follow the course template
([dlops-io/project-setup-template](https://github.com/dlops-io/project-setup-template/tree/milestone3)). Our project
has four additional containers: `trend-scoring`, `rag-indexer`, `embedding-tuner` and `shared`.

```
.
├── docker-compose.yml        # the whole pipeline + app, one command (all containers share one GCS bucket)
├── docker-compose.gar.yml    # same stack, images pulled from Artifact Registry (just run-gar)
├── justfile                  # just run | pipeline | test | push-images | train-vertex | pipeline-vertex | deploy-api | ...
├── .env.example              # settings & switches (copy to .env, never commit .env)
├── configs/pipeline.yaml     # every stage's parameters (recorded in each manifest, baked into the images)
├── src/                      # one folder per container (course template layout)
│   ├── data-collector/       # ingestion: Hacker News · arXiv · Hugging Face Daily Papers → raw jsonl
│   ├── data-processor/       # preprocessing: normalize · clean · language filter · dedup · hash authors → parquet
│   ├── model-training/       # topic_model: MiniLM embeddings → BERTopic (UMAP + HDBSCAN + c-TF-IDF) | KMeans
│   ├── trend-scoring/        # trends: topic×day series → LSTM (primary) vs baselines; backtest; W&B
│   ├── rag-indexer/          # rag: paper knowledge base → chunk → embed → ChromaDB (+ file-based export)
│   ├── embedding-tuner/      # MS3: fine-tunes the MiniLM retrieval encoder on the knowledge base (W&B, Vertex AI)
│   ├── api-service/          # api: FastAPI backend, deployed on Cloud Run (MS3)
│   ├── frontend-app/         # frontend: static app (3 screens) served by nginx, proxies /api
│   ├── ml-workflow/          # MS3: Vertex AI Pipelines (pipeline.py) + Vertex AI custom job (submit_training.py)
│   ├── shared/               # rp_common: snapshot ids, manifests, GCS store, logging, embeddings, W&B tracking
│   ├── model-deploy/         # Cloud Run deploy lives in scripts/deploy_api.sh (see its README)
│   ├── mcp-service/          # placeholder (later milestone)
│   └── deployment/           # placeholder (MS5: Kubernetes / Ansible)
├── scripts/                  # deploy_api.sh · deploy_nightly.sh · setup_vertex_project.sh · push_images.sh · smoke_test.sh · ...
├── notebooks/                # eda.ipynb: interactive EDA on the real pipeline data
├── data/kb/raw/              # RAG knowledge base: conference paper files (committed to git)
└── docs/                     # architecture · experiments · pipeline · rag · data_versioning · setup_vm · evidence/
```

Each container has its own `Dockerfile`, `pyproject.toml`, `uv.lock`, package folder, `tests/` and `README.md`.

| I want to… | Go to |
|---|---|
| understand the app design (Process / Execution / State, GCP services) | [docs/architecture.md](docs/architecture.md) |
| see the experiments, results and limits | [docs/experiments.md](docs/experiments.md) |
| read about one container | its `README.md`: [ingestion](src/data-collector/README.md) · [preprocessing](src/data-processor/README.md) · [topic_model](src/model-training/README.md) · [trends](src/trend-scoring/README.md) · [rag](src/rag-indexer/README.md) · [api](src/api-service/README.md) · [frontend](src/frontend-app/README.md) · [ml-workflow](src/ml-workflow/README.md) |
| change a parameter | [configs/](configs/README.md) |
| set up a VM / GCP | [docs/setup_vm.md](docs/setup_vm.md), [scripts/](scripts/README.md) |
| see open items | [TODO.md](TODO.md) |

## 9. Local quick start (docker compose)

```bash
git clone <repo> researchpulse && cd researchpulse && git checkout milestone3
just setup        # creates .env and secrets/; set DATA_BUCKET (docs/setup_vm.md)
just run          # build + run the pipeline + start the app: http://localhost:8080, API docs http://localhost:8000/docs
just logs         # follow all container logs
just test         # unit tests inside the containers
just smoke        # smoke test against the running stack
just stop
```

| Container | Input | Output (`data/<stage>/<snapshot_id>/`) | Key libraries |
|---|---|---|---|
| `ingestion` | HN Algolia / arXiv / Hugging Face APIs | `raw/…/{hackernews,arxiv,huggingface}.jsonl` | urllib, fastembed |
| `preprocessing` | raw snapshot | `processed/…/posts.parquet` + cumulative `warehouse/posts.parquet` | pandas, pyarrow, langdetect |
| `topic_model` | warehouse | `topics/…/{doc_topics.parquet, topics.json}` | fastembed (ONNX MiniLM), BERTopic |
| `trends` | warehouse + topics | `trends/…/{topic_daily.parquet, trends.json, backtest.json, lstm.npz}` | JAX + optax, scikit-learn |
| `rag` | paper files in `data/kb/raw/` | ChromaDB collection + `rag/…/{papers, chunks}.parquet`, `chroma/` | chromadb, fastembed |
| `api` | latest snapshots | REST API (:8000 locally, Cloud Run in MS3) | FastAPI, uvicorn |
| `frontend` | `/api/*` | web app on :8080 | nginx, vanilla JS |

Data sources and how each one is collected (30-day lag, the HN AI/ML filter, Hugging Face as an attention signal):
[src/data-collector/README.md](src/data-collector/README.md).

## 10. Data versioning

Every pipeline run gets one snapshot id, for example `20261023T064636Z-158194`. Each stage writes
`<stage>/<snapshot_id>/manifest.json` (in the bucket and in the local cache). The manifest records the parameters,
the SHA-256 and row count of every output, the parent snapshot it consumed, and the image version and git commit.
`<stage>/LATEST` points to the newest snapshot. `SNAPSHOT_ID=<id>` (or `--snapshot-id` on Vertex AI) re-runs a stage
on an exact data version. The API exposes all of this at `GET /api/meta`. See
[docs/data_versioning.md](docs/data_versioning.md).

```
gs://unique-voice-511517-b8-researchpulse-data/data/
├── state/ · raw/<sid>/ · raw/LATEST                ← ingestion (nightly Cloud Run job)
├── processed/<sid>/ · warehouse/posts.parquet      ← preprocessing (nightly Cloud Run job / Vertex pipeline)
├── topics/<sid>/                                   ← topic_model (Vertex pipeline / custom job)
├── trends/<sid>/ (incl. lstm.npz)                  ← trends (Vertex pipeline / custom job)
├── rag/<sid>/ (incl. chroma/) · kb/raw/            ← rag
└── experiments/*.jsonl                             ← experiment logs (W&B is the richer view)
```

## 11. Models and experiments

- **Topics:** all-MiniLM-L6-v2 embeddings (384-d) → BERTopic (UMAP to 5 dims, HDBSCAN, c-TF-IDF keywords), fitted on
  a 50k sample and applied to every post with `transform()`. KMeans is the baseline.
- **Trends, primary model: LSTM.** One LSTM is shared by all topics. It reads the last 28 days of a topic (volume,
  engagement, authors, share of the day's posts, per-source counts) and outputs P(next-7-day volume ≥ 1.3× the last 7
  days). It is compared with the three MS1 baselines, engagement, a rule score and a logistic regression.
- **Evaluation:** time-ordered backtest with a 7-day embargo; metric precision@5. Latest result (snapshot
  `20261023T064636Z-158194`, tracked in W&B): **LSTM 0.674**, logreg 0.572, engagement 0.222, popularity 0.138, with
  a base rate of 0.195.

Datasets, hyperparameters, all results, ablations and known limits: [docs/experiments.md](docs/experiments.md).

## 12. RAG pipeline (LLM track)

The knowledge base is a corpus of NeurIPS / ICML / ICLR papers in `data/kb/raw/`, separate from the daily trend
data. Papers are normalized, deduplicated, chunked (200-word windows, overlap 40), embedded with MiniLM and stored in
ChromaDB with their metadata. In MS3 the rag stage also exports the collection as a file-based index
`rag/<sid>/chroma/` to the bucket, and the api on Cloud Run opens it without a Chroma server.
`GET /api/search` returns the top-k chunks. `GET /api/topics/{id}/explain` retrieves papers for a topic's keywords
and asks Gemini (Vertex AI) for an explanation grounded in those papers with `[n]` citations. Design:
[docs/rag.md](docs/rag.md).

## 13. Responsible data use

- We collect only public data: HN stories (no comment texts), arXiv metadata and public Hugging Face metadata.
- Author names are replaced by salted SHA-256 hashes during preprocessing. The salt comes from Secret Manager on GCP.
- No keys in git or in images: `.env` and `secrets/` are git-ignored and excluded from the build context. On GCP every
  service runs as an attached service account (ADC).
- Least privilege: the api's identity only reads the bucket and calls Vertex AI; `trainer-sa` reads and writes the
  bucket and reads only the secrets it needs. The public API is read-only.
