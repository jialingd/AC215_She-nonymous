# App design: solution and technical architecture

This follows the structure from AC215 Lecture 12 (App Design): **Solution Architecture** (Process →
Execution → State) shows the building blocks; **Technical Architecture** shows how containers, ports
and cloud services connect from development to deployment. §3 is the local / VM stack of MS2 (still how we
develop and test); **§4 is the MS3 production architecture on GCP** (Vertex AI, Cloud Run, nightly jobs, monitoring).

The MS4 application design document, with the wireframes and user flows, the data flow and sequence diagrams,
the API contract and the code organization, is [app_design.md](app_design.md).

## 1. Problem → building blocks

ResearchPulse answers one question for researchers: *which AI/ML topics are still small but growing,
and why?* To answer it the app needs to:

1. collect public AI/ML activity every day: **Hacker News** discussion (AI/ML stories), **arXiv** papers,
   and **Hugging Face** (Daily Papers as an attention signal; models and datasets are implemented but stay switched off: the API can only page newest-first and they were noisy in the EDA, see TODO.md),
2. clean it and group the documents into topics,
3. predict which topics are about to grow, with an **LSTM** trained on every topic's daily history
   (compared against simpler baselines in a backtest),
4. explain each trend with evidence from a **paper knowledge base** (NeurIPS / ICML / ICLR papers),
   and show the ranking, evidence and explanation in a web app.

## 2. Solution architecture

### Process (people)

| Who | What they do |
|---|---|
| **Users** (researchers, students) | open the trends dashboard, filter by research area, open a topic to see its growth curve and evidence posts, ask *why is it rising?*, keep a watchlist |
| **Data scientists** | EDA in the notebook, topic-model experiments (BERTopic vs KMeans grid), LSTM vs baseline backtests (precision@5), HN filter evaluation, RAG retrieval checks |
| **Developers** | build and containerize the services, API and frontend; run the pipeline on the GCP VM; manage images and data versions |

### Execution (code)

| Block | Where | Interface |
|---|---|---|
| Interactive notebook (EDA) | `notebooks/eda.ipynb` | human, Jupyter |
| ML pipeline: data collector | `src/data-collector`: one module per source (Hacker News, arXiv and Hugging Face Daily Papers implemented) | CLI / Docker Compose (one-shot job) |
| ML pipeline: data processor | `src/data-processor` | CLI / Docker Compose |
| ML pipeline: model training | `src/model-training` (BERTopic topics), `src/trend-scoring` (LSTM trend model + baselines + backtest) | CLI / Docker Compose |
| ML pipeline: knowledge-base builder | `src/rag-indexer`: NeurIPS / ICML / ICLR papers → chunk → embed → ChromaDB | CLI / Docker Compose |
| ML workflow (MS3) | `src/ml-workflow`: Vertex AI pipeline `preprocessing → topic-model → trends` (KFP v2) and one-stage Vertex custom jobs; W&B tracking in `rp_common/tracking.py` | `just pipeline-vertex`, `just train-vertex` |
| Model deploy | the api loads the **latest versioned snapshot** of every stage (`<stage>/LATEST` in the bucket, checked every minute); a new pipeline run = a new model version served within a minute, no restart | file contract |
| Backend: API service | `src/api-service` (FastAPI); request-logging middleware + data-freshness rules (MS3); assistant `api/chat.py`, post search, warm-up (MS4) | HTTP :8000 locally; Cloud Run `researchpulse-api` (https) |
| Backend: vector DB | locally the `chromadb/chroma:1.5.9` container; on Cloud Run the file-based index `rag/<sid>/chroma/` exported by `rag` and opened in-process (`PersistentClient`) | HTTP :8001 locally; file contract in production |
| LLM | Gemini 3.5 Flash on Vertex AI (ADC, service account; `GEMINI_API_KEY` for local dev) for evidence-grounded explanations; template fallback on any error | HTTPS |
| Frontend | `src/frontend-app/` (React 18 + Vite, 5 screens + the assistant, served by nginx); nginx config rendered from `API_UPSTREAM` / `PORT` | HTTP :8080 locally; Cloud Run `researchpulse-frontend` (https) |

### State (source, data, models)

| Store | What it holds | Status |
|---|---|---|
| **Source control**: GitHub | code, Dockerfiles, `uv.lock`, configs, docs, evidence, paper files in `data/kb/raw/` | ✅ |
| **Artifact registry**: Google Artifact Registry (`us-east1-docker.pkg.dev/unique-voice-511517-b8/researchpulse`) | the 7 container images, `linux/amd64`, tagged `0.3.0` and `<git sha>`; Cloud Run, Vertex AI and the nightly jobs reference `:<sha>` | ✅ `just push-images` |
| **Data store**: one **GCS bucket** shared by all containers (`DATA_BUCKET`) | HN collection state, raw / processed snapshots, cumulative warehouse, manifests, experiment logs, paper files | ✅ every stage pulls its inputs and pushes its outputs (`rp_common/remote.py`); `./data` is each container's cache |
| **Model artifacts** | `topics/<sid>/` (topic assignments, keywords, `embeddings.npy`, `embedder.joblib`), `trends/<sid>/` (LSTM ranking, backtest, model version in manifest) | ✅ in the same bucket, versioned by snapshot ID |
| **Secrets** | locally: the `data-service-account` key in `secrets/` (git-ignored). In production: **no key files** — runtime service accounts attached to Cloud Run / Vertex (`data-service-account`, `trainer-sa`, `frontend-sa`) + ADC; `AUTHOR_HASH_SALT` and `WANDB_API_KEY` in **Secret Manager**, read by the job itself (`rp_common/secret_env.py`) | ✅ |
| **Experiment store**: Weights & Biases (project `researchpulse`) | per run: parameters, snapshot id, git sha, loss per epoch, precision@5 per scorer, LSTM weights as a model artifact; `experiments/*.jsonl` in the bucket as the key-less fallback | ✅ MS3 |
| **Knowledge base**: ChromaDB | paper chunks (NeurIPS / ICML / ICLR) + MiniLM embeddings + metadata (venue, year, title, url); source paper files committed to git in `data/kb/raw/` | ✅ locally in `data/chroma_server`; in production exported per snapshot to `rag/<sid>/chroma/` in the bucket (31,090 papers) |

### Diagram

```mermaid
flowchart TB
    subgraph PROC["PROCESS · people"]
        direction LR
        DEV["👩‍💻 Developers<br/>build & deploy app"]
        DS["🔬 Data scientists<br/>EDA · experiments · backtests"]
        USR["🎓 Users (researchers)<br/>browse trends · ask why"]
    end

    subgraph EXEC["EXECUTION · code"]
        direction LR
        NB["Interactive notebook<br/>notebooks/eda.ipynb"]
        subgraph PIPE["ML pipeline (containers · CLI + automation)"]
            direction TB
            ING["ingestion<br/>Data collector"] --> PRE["preprocessing<br/>Data processor"]
            PRE --> TM["topic_model<br/>BERTopic"]
            TM --> TR["trends<br/>LSTM + baselines"]
            KBF[("data/kb/raw<br/>conference papers")] --> RAG["rag<br/>papers · chunk · embed"]
        end
        subgraph BACK["Backend"]
            direction TB
            API["API service<br/>FastAPI :8000"]
            VDB["Vector DB service<br/>ChromaDB"]
        end
        LLM["LLM<br/>Gemini (optional)"]
        FE["Frontend<br/>React + nginx :8080"]
    end

    subgraph STATE["STATE · source, data, models"]
        direction LR
        GH[("Source control<br/>GitHub")]
        GAR[("Artifact registry<br/>GAR images")]
        DATA[("Data store<br/>GCS bucket (shared by all containers)")]
        KB[("Knowledge base<br/>paper files · ChromaDB")]
    end

    DS --> NB
    DS --> PIPE
    DEV --> GH
    DEV --> GAR
    USR --> FE
    FE -->|/api| API
    API --> VDB
    API -.->|explain| LLM
    RAG --> VDB
    KB -.->|paper files in git| RAG
    VDB --- KB
    PIPE --> DATA
    API --> DATA
    NB --> DATA
```

## 3. Technical architecture: development stack (docker compose, VM) — MS2

```mermaid
flowchart LR
    subgraph DEVS["Developers / data scientists"]
        IDE["IDE / CLI<br/>(VS Code, uv)"]
        JUP["Jupyter<br/>eda.ipynb"]
    end
    USER["User<br/>browser"]

    subgraph GCP["Google Cloud Platform · project researchpulse"]
        GAR[("Artifact Registry<br/>us-east1 · researchpulse/*")]
        GCS[("Cloud Storage bucket DATA_BUCKET<br/>snapshots + model artifacts<br/>(read/write by every container)")]
        GEM["Gemini API<br/>(optional)"]
        subgraph VM["Compute Engine VM · researchpulse-vm (e2-standard-2, Ubuntu 24.04)"]
            subgraph COMPOSE["docker compose · network researchpulse_default"]
                direction TB
                subgraph JOBS["one-shot pipeline jobs (exit 0 → next starts)"]
                    direction LR
                    I["ingestion"] --> P["preprocessing"] --> T["topic_model"] --> TRD["trends (LSTM)"]
                    T --> R["rag"]
                end
                C["chromadb<br/>:8000 → host :8001"]
                A["api (FastAPI)<br/>:8000"]
                F["frontend (nginx)<br/>:80 → host :8080"]
            end
            PD[("Persistent disk<br/>./data = local cache<br/>secrets/ = SA key")]
            CRON["cron (just schedule)<br/>nightly just pipeline"]
        end
    end
    GH[("GitHub<br/>milestone3")]

    IDE -->|git push| GH
    GH -->|git clone · just run| VM
    IDE -->|just push-images · HTTPS 443| GAR
    GAR -->|just pull-images| COMPOSE
    USER -->|HTTP 8080| F
    F -->|/api → http://api:8000| A
    A -->|HTTP 8000| C
    R -->|HTTP 8000| C
    A -.->|HTTPS 443| GEM
    CRON --> JOBS
    JOBS <-->|pull inputs / push outputs<br/>as data-service-account| GCS
    A -->|pull latest snapshot| GCS
    JOBS --> PD
    C --> PD
    I -->|HTTPS 443| EXT["HN Algolia · arXiv · Hugging Face"]
    JUP -.->|reads snapshots| GCS
```

| Component | Port / protocol | Notes |
|---|---|---|
| frontend (nginx) | host 8080 → container 80 | serves static app, proxies `/api`, `/docs`, `/health` to `api:8000` |
| api (FastAPI) | 8000 | Swagger at `/docs`; reads `data/` and queries ChromaDB |
| chromadb | host 8001 → container 8000 | persistent (`IS_PERSISTENT=TRUE`), data in `data/chroma_server` |
| pipeline jobs | none | one-shot; ordered with `depends_on: service_completed_successfully`; nightly via cron |
| external APIs | HTTPS 443 | HN Algolia, arXiv API, Hugging Face Hub, Gemini |
| GCS bucket | HTTPS 443 | every pipeline container and the api, via `google-cloud-storage` (`rp_common/remote.py`), authenticated as `data-service-account` |
| GAR | HTTPS 443 | `just push-images`, `just pull-images` |

## 4. Technical architecture: production on GCP — MS3

Same images, same code, no docker compose: every piece of the MS2 stack became a managed GCP service, and the
containers talk to each other only through the bucket.

```mermaid
flowchart LR
    DEV["Developer<br/>gcloud · just"]
    USER["User<br/>browser"]
    GH[("GitHub<br/>milestone3")]
    WB[("Weights & Biases<br/>project researchpulse")]
    EXT["HN Algolia · arXiv · Hugging Face"]

    subgraph DATAPROJ["GCP project unique-voice-511517-b8 (data, images, serving) · us-east1"]
        GAR[("Artifact Registry<br/>7 images :sha / :0.3.0")]
        GCS[("Cloud Storage DATA_BUCKET<br/>raw · warehouse · topics · trends · rag/chroma<br/>manifests · LATEST pointers · experiments")]
        SM[("Secret Manager<br/>author-hash-salt · wandb-api-key")]
        subgraph NIGHTLY["nightly data run · 03:30 UTC"]
            direction LR
            SCH["Cloud Scheduler"] --> WF["Cloud Workflows<br/>researchpulse-nightly"]
            WF --> J1["Cloud Run Job<br/>ingestion"] --> J2["Cloud Run Job<br/>preprocessing"]
        end
        subgraph SERVING["serving · scale to zero"]
            direction LR
            FE["Cloud Run service<br/>researchpulse-frontend<br/>nginx · frontend-sa (no roles)"]
            API["Cloud Run service<br/>researchpulse-api<br/>FastAPI · 2 vCPU / 4 Gi<br/>data-service-account"]
            FE -->|"/api → https (SNI)"| API
        end
        subgraph OBS["observability"]
            LOG["Cloud Logging<br/>JSON lines: severity · httpRequest · trace<br/>freshness WARNINGs"]
            MET["Cloud Monitoring<br/>Cloud Run metrics: requests · latency<br/>instances · CPU · memory"]
        end
    end

    subgraph GPUPROJ["GCP project with the training quota (Haoyang's)"]
        VP["Vertex AI Pipelines<br/>preprocessing → topic-model → trends<br/>(KFP v2, A100 or CPU)"]
        VJ["Vertex AI custom job<br/>one stage · pinned snapshot"]
        GEM["Gemini 3.5 Flash<br/>(Vertex AI, location global)"]
        TSA["trainer-sa"]
    end

    DEV -->|git push| GH
    DEV -->|just push-images| GAR
    DEV -->|just deploy-api / deploy-frontend / deploy-nightly| SERVING
    DEV -->|just pipeline-vertex / train-vertex| VP
    GAR -.->|image :sha| J1 & J2 & API & FE & VP & VJ
    J1 -->|HTTPS| EXT
    J1 & J2 <-->|raw · state · warehouse| GCS
    SM -.->|salt| J2
    SM -.->|salt · W&B key| TSA
    TSA --- VP & VJ
    VP & VJ <-->|pull warehouse · push topics/ trends/| GCS
    VP & VJ -->|params · loss · precision@5 · lstm.npz| WB
    API -->|LATEST every minute · snapshot files| GCS
    API -->|explain: ADC| GEM
    USER -->|https| FE
    API & FE -->|stdout| LOG
    SERVING --> MET
```

**Who runs as what (IAM).** Nothing in production uses a key file. `researchpulse-api` runs as
`data-service-account` (Storage Object Admin on the bucket, Vertex AI User in the Gemini project);
`researchpulse-frontend` as `frontend-sa`, which has no roles at all (it only proxies); the nightly jobs, the
workflow and the Vertex AI steps as `trainer-sa` (bucket, Artifact Registry Reader, Secret Accessor, Vertex AI User).
Training runs in a second project because the course's A100 quota lives there: `scripts/setup_vertex_project.sh`
creates `trainer-sa` in that project and grants it the data project's bucket, images and secrets, so jobs are billed
there and their outputs land in our bucket. Developers deploy with their own `gcloud auth login` (Cloud Run Admin,
Artifact Registry Writer, Service Account User, Logs / Monitoring Viewer).

**How data flows through the day.** 03:30 UTC: Scheduler → Workflows → `ingestion` job (new `raw/<sid>`, then the
`state/` files) → `preprocessing` job (`warehouse/posts.parquet`). Training is on demand (`just pipeline-vertex` or
`just train-vertex`), writes `topics/<sid>/`, `trends/<sid>/` (+ `lstm.npz`) and moves `LATEST`; the api notices
within a minute. Until then `/api/meta` reports `warehouse_newer: true` and logs a WARNING — the freshness rule that
fired for real on 2026-11-11 (`docs/evidence/screenshots/ms3_cloud_logging_warnings.png`).

| Component | Endpoint / protocol | Notes |
|---|---|---|
| `researchpulse-frontend` | https://researchpulse-frontend-tlsaah5zqa-ue.a.run.app | nginx on `$PORT` (8080); `/api`, `/docs`, `/health` proxied to the api with `proxy_ssl_server_name on`; 1 vCPU / 256 Mi; 0–2 instances |
| `researchpulse-api` | https://researchpulse-api-tlsaah5zqa-ue.a.run.app | uvicorn on `$PORT`; 2 vCPU / 4 Gi (warehouse + Chroma index in memory, ~65 % used), concurrency 4, 0–2 instances, timeout 300 s; cold start 10–30 s (snapshot download) |
| Chroma index | file in the bucket `rag/<sid>/chroma/` | opened in-process by the api; no vector-DB server in production |
| Gemini | Vertex AI `generateContent`, location `global` | `gemini-3.5-flash`; 2.x names 404 since Nov 2026; template fallback with `llm_error` |
| nightly jobs | Cloud Run Jobs, image `:<sha>` | ingestion then preprocessing, via Workflows; `just nightly-status` |
| Vertex AI | Pipelines + custom jobs | `src/ml-workflow/`; A2 (A100) or E2/N1 by `--a2` |
| logs | Cloud Logging, `resource.type="cloud_run_revision"` | queries in `docs/monitoring.md`; `just cloud-logs` |
| metrics | Cloud Run → service → Metrics | request count by status, latency p50/95/99, instances, CPU, memory |

What is *not* in production yet: Kubernetes and continuous deployment (MS5; CI runs on every push since MS4), an alerting policy on the logs, a persistent watchlist,
non-root containers.

## 5. Lecture 12 checklist

| Lecture component | ResearchPulse | Status |
|---|---|---|
| Screenflow & wireframes | 4 screens from the MS1 / MS2 mock-up ([mockup.md](mockup.md)) plus Explore and the assistant (MS4), user flows in [app_design.md](app_design.md) | ✅ |
| Process: users / data scientists / developers | §2 | ✅ |
| Interactive notebooks | `notebooks/eda.ipynb` (on the real pipeline data) | ✅ |
| ML pipeline: collector → processor → training → deploy | `ingestion → preprocessing → topic_model → trends (LSTM)`, `rag` builds the paper index, served by `api` | ✅ (HN, arXiv and Hugging Face Daily Papers collectors live) |
| LLMs | Gemini 3.5 Flash on Vertex AI, grounded on retrieved papers, template fallback | ✅ MS3 |
| Frontend / backend / vector DB | `frontend`, `api`, `chromadb` locally; Cloud Run services + file-based Chroma index in production | ✅ |
| Source control | GitHub | ✅ |
| Artifact registry | `just push-images` (team GAR, `:<sha>`) | ✅ |
| Data store / model store | one GCS bucket read / written by every container, snapshots + manifests | ✅ |
| Knowledge base | ChromaDB over the NeurIPS / ICML / ICLR files in `data/kb/raw/` | ✅ |
| Secrets outside git | `.env` / `secrets/` git-ignored; production uses service accounts + Secret Manager, no key files | ✅ |
| ML workflow (Vertex AI) | `src/ml-workflow/pipeline.py`, custom jobs, W&B tracking | ✅ MS3 |
| Serverless deployment | Cloud Run services + nightly Cloud Run Jobs | ✅ MS3 |
| Monitoring | Cloud Logging (structured), Cloud Run metrics, data-freshness rules (`docs/monitoring.md`) | ✅ MS3 |
| CI | GitHub Actions: lint, build, tests, coverage and browser tests on every push / PR (`.github/workflows/ci.yml`) | ✅ MS4 |
| Kubernetes (GKE), continuous deployment | Cloud Run for now | ⏭ MS5 |
