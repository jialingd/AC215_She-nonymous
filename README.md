# ResearchPulse: Early Detection of Emerging AI/ML Research Trends

**AC215 Milestone 2: MLOps infrastructure** · Haoyang Yu, Esther Li, Bernice Yuan, Jialing Deng

ResearchPulse collects public AI/ML activity from arXiv, Meta Kaggle, Hugging Face, Hacker News and Google Trends. It groups the documents into semantic topics and ranks the topics that are small now but growing. Each trend is explained with evidence retrieved from a knowledge base of NeurIPS, ICML, ICLR and arXiv papers.

MS2 delivers a reproducible, containerized pipeline. One command runs everything:

```mermaid
flowchart TB
    SRC["<b>data sources</b><br/>arXiv · Meta Kaggle · Hugging Face<br/>Hacker News · Google Trends<br/>(or synthetic sample offline)"]
    SRC --> ING["<b>ingestion</b><br/>raw/{sid}/*.jsonl"]
    ING --> PRE["<b>preprocessing</b><br/>normalize · clean · dedup · hash authors<br/>warehouse/posts.parquet"]
    PRE --> TM["<b>topic_model</b><br/>MiniLM → BERTopic<br/>topics/{sid}"]
    TM --> TR["<b>trends</b><br/>features · emerging score · backtest<br/>trends/{sid}"]
    PRE -->|arXiv papers| RAG["<b>rag</b><br/>paper knowledge base<br/>chunk · embed"]
    KB[("<b>paper files</b><br/>NeurIPS · ICML · ICLR<br/>data/kb/raw")] --> RAG
    RAG --> CH[("<b>chromadb</b><br/>vector DB")]
    TR --> API["<b>api</b><br/>FastAPI :8000"]
    CH --> API
    API -.->|optional| LLM["Gemini<br/>explanations"]
    API --> FE["<b>frontend</b><br/>nginx :8080"]
    FE --> U(("user"))

    classDef job fill:#e8f1fb,stroke:#4C72B0,color:#111
    classDef svc fill:#eaf6ec,stroke:#55A868,color:#111
    class ING,PRE,TM,TR,RAG job
    class CH,API,FE svc
```

Blue boxes are one-shot pipeline containers. Each one starts only after the previous one exits
successfully, and each writes a versioned snapshot `data/<stage>/{sid}/` with a `manifest.json`.
Green boxes are long-running services. Detailed design: [docs/architecture.md](docs/architecture.md)
(solution and technical architecture) and [docs/pipeline.md](docs/pipeline.md).

```bash
just run        # = docker compose up --build  (pipeline runs start-to-finish, then the app starts)
```

Open http://localhost:8080 for the app and http://localhost:8000/docs for the API (Swagger).

We built both tracks of the milestone. The core of the project is a non-LLM pipeline: ingestion, preprocessing, then a baseline topic model and trend model. The LLM explanation layer needs retrieval, so we also built a RAG pipeline: chunking, vectorization, ChromaDB, and an end-to-end retrieval example.

---

## ⚠️ Open to-dos before submission

- [ ] **Push images to Artifact Registry and data to Cloud Storage** (`just push-images`, `just gcs-push` on the VM; steps in [scripts/README.md](scripts/README.md)), then screenshot both Console pages for the evidence folder.
- [ ] Collectors for arXiv, Meta Kaggle, Hugging Face and Google Trends (interfaces in `src/data-collector/src/ingestion/sources/`).
- [ ] Commit the conference paper files to `data/kb/raw/` (format in [src/rag-indexer/README.md](src/rag-indexer/README.md)).
- [ ] Re-run the experiments in `docs/experiments.md` on the new sources.
- [ ] Set `GEMINI_API_KEY` in `.env` on the VM so *why is it rising* uses the LLM instead of the template.

### Where to find what

| I want to… | Go to |
|---|---|
| understand the app design (Process / Execution / State, ports, GCP services) | [docs/architecture.md](docs/architecture.md) |
| see the data exploration behind our preprocessing and modelling choices | [notebooks/eda.ipynb](notebooks/eda.ipynb) |
| read about one container (inputs, outputs, settings, how to run it alone) | the `README.md` in each folder: [ingestion](src/data-collector/README.md) · [preprocessing](src/data-processor/README.md) · [topic_model](src/model-training/README.md) · [trends](src/trend-scoring/README.md) · [rag](src/rag-indexer/README.md) · [api](src/api-service/README.md) · [frontend](src/frontend-app/README.md) |
| change a parameter | [configs/](configs/README.md) |
| reproduce a run / see evidence | [docs/](docs/README.md), [scripts/](scripts/README.md) |
| understand the shared library | [src/shared/rp_common/](src/shared/rp_common/README.md) |

## 1. Repository layout

```
.
├── docker-compose.yml          # the whole pipeline + app, one command
├── docker-compose.gar.yml      # same stack, images pulled from Artifact Registry (just run-gar)
├── justfile                    # just run | pipeline | app | logs | evidence | test | local
├── .env.example                # API keys & switches (copy to .env, never commit .env)
├── configs/pipeline.yaml       # every stage's parameters (recorded in each manifest)
└── src/                      # one folder per container (course template layout)
│   ├── data-collector/       # ingestion: HN (implemented) · arXiv · Meta Kaggle · Hugging Face · Google Trends → raw jsonl
│   ├── data-processor/       # preprocessing: normalize · validate · clean · language filter · dedup · hash authors → parquet
│   ├── model-training/       # topic_model: fastembed MiniLM embeddings → BERTopic (UMAP+HDBSCAN+c-TF-IDF) | KMeans
│   ├── trend-scoring/        # trends: topic×day features → rule score, 3 baselines, logistic regression, backtest
│   ├── rag-indexer/          # rag: paper knowledge base (conference files + arXiv) → chunk → embed → ChromaDB
│   ├── api-service/          # api: FastAPI backend for the app
│   ├── frontend-app/         # frontend: static app (3 screens from MS1) served by nginx, proxies /api
│   ├── shared/rp_common/     # shared lib: snapshot ids, manifests, logging, embeddings
│   ├── mcp-service/          # placeholder (later milestone)
│   ├── model-deploy/         # placeholder (later milestone)
│   ├── ml-workflow/          # placeholder (later milestone; MS2 orchestration = docker compose)
│   └── deployment/           # placeholder (later milestone; MS2 = scripts/push_images.sh, sync_gcs.sh)
│       (each container: Dockerfile + pyproject.toml + uv.lock + src/ + tests/ + README.md)
├── notebooks/                  # eda.ipynb: interactive EDA notebook (executed, outputs saved)
├── data/sample/                # SYNTHETIC sample (offline demo + known ground truth)
├── scripts/                    # make_sample_data.py · run_local.sh · collect_evidence.sh · push_images.sh · sync_gcs.sh
└── docs/                       # architecture.md · setup_vm.md · pipeline.md · data_versioning.md · rag.md · experiments.md · evidence/
```

## 2. Containers

| Container | Input | Output (`data/<stage>/<snapshot_id>/`) | Key libraries |
|---|---|---|---|
| `ingestion` | HN / arXiv / Kaggle / Hugging Face / Google Trends APIs, or `data/sample` | `raw/…/{hackernews,arxiv,kaggle,huggingface,google_trends}.jsonl` | urllib (+ the collectors' libraries as they land) |
| `preprocessing` | raw snapshot | `processed/…/posts.parquet`, `rejected.parquet`, `google_trends.parquet`, plus the cumulative `warehouse/posts.parquet` | pandas, pyarrow, langdetect |
| `topic_model` | warehouse | `topics/…/{doc_topics.parquet, topics.json, embeddings.npy}` | fastembed (ONNX MiniLM), BERTopic, UMAP, HDBSCAN |
| `trends` | warehouse + topics | `trends/…/{topic_daily.parquet, trends.json, backtest.json}` | pandas, scikit-learn |
| `rag` | paper files in `data/kb/raw/` + arXiv from the warehouse | ChromaDB collection + `rag/…/{papers.parquet, chunks.parquet, retrieval_examples.json}` | chromadb, fastembed |
| `chromadb` | n/a | vector DB server (`chromadb/chroma:1.5.9`) | n/a |
| `api` | latest snapshots + ChromaDB | REST API on :8000 | FastAPI, uvicorn |
| `frontend` | `/api/*` | web app on :8080 | nginx, vanilla JS |

Each Python container has its own `pyproject.toml` and `uv.lock`, and installs with `uv sync --locked` in its Dockerfile. All images build from the repo root as the build context, so they can share `src/shared/rp_common`.

The pipeline containers are one-shot jobs. Each one starts only after the previous one has `service_completed_successfully`, so `docker compose up` always runs the stages in order.

## 3. Quick start

Full GCP VM walkthrough: [docs/setup_vm.md](docs/setup_vm.md).

Commands are run with [`just`](https://just.systems) (install: `sudo apt-get install -y just`, `brew install just`, or `uv tool install rust-just`); `just` alone lists every recipe.

```bash
git clone <repo> researchpulse && cd researchpulse && git checkout milestone2
just setup                 # creates .env from .env.example; add API keys (Kaggle, Hugging Face, Gemini) if you have them
just run                   # build + run pipeline + start app   (first build ≈ 5–8 min)
just logs                  # follow all container logs
just evidence              # copy logs + outputs of this run into docs/evidence/<snapshot_id>/
just pipeline              # collect again → new snapshot (run daily to grow the time series)
just stop
```

Data sources (one collector module each in `src/data-collector/src/ingestion/sources/`):

| Source | Status | `.env` |
|---|---|---|
| Hacker News | ✅ implemented: AI/ML stories of the **past 3 years up to 30 days ago** (any link: papers, blogs, news, GitHub), kept if they link to an AI venue / lab or any *.ai site, an AI/ML arXiv paper, contain an AI/ML keyword or are semantically close to AI/ML; **day-relative popularity tiers** (top 5 % and 75–95th percentile all kept, lower 75 % sampled at 20 % with weight 5); popularity = points, comment count, percentile (no comment texts); fetched nightly and incrementally (`just schedule`) | none |
| arXiv | interface ready, collector in progress | none |
| Meta Kaggle | interface ready, collector in progress | `KAGGLE_USERNAME`, `KAGGLE_KEY` |
| Hugging Face | interface ready, collector in progress | `HF_TOKEN` (optional) |
| Google Trends | interface ready, collector in progress | none |

A source whose collector is not written yet is skipped with a log line. If no source returns data, the synthetic sample is used; `INGESTION_MODE=sample` forces it (offline demo).

Without Docker (debugging): `just local` runs every stage in its own uv venv. It uses the TF-IDF embedding fallback, so no model download is needed.

### GCP: Artifact Registry and Cloud Storage

Images and data can live in GCP instead of only on the VM. Set `GCP_PROJECT` (plus optionally
`GCP_REGION`, `GAR_REPO`, `GCS_BUCKET`) in `.env`, run `gcloud auth login` once, then:

```bash
just push-images   # build the 7 images and push them to Artifact Registry (:0.2.0 and :<git sha>)
just run-gar       # on any VM: pull those images and run without building
just gcs-push      # upload data/ snapshots, warehouse, model artifacts, experiment logs to GCS
just gcs-pull      # restore them on a fresh VM
```

See [scripts/README.md](scripts/README.md) and [docs/architecture.md](docs/architecture.md#3-technical-architecture-gcp).

## 4. Data versioning

Every pipeline run gets one snapshot ID, for example `20261013T182521Z-fe0185`. Each stage writes `data/<stage>/<snapshot_id>/manifest.json` with:

- the parameters used
- the SHA-256 and row count of every output file
- the parent snapshot and file hashes it consumed
- the image version and git commit

`data/<stage>/LATEST` points to the newest snapshot. Set `SNAPSHOT_ID=<id>` to re-run any downstream stage on an exact data version. The API exposes all of this at `GET /api/meta`.

See [docs/data_versioning.md](docs/data_versioning.md), which also covers the optional DVC + GCS remote.

## 5. Baseline model and experiments (non-LLM track)

- **Topics:** 384-dimensional all-MiniLM-L6-v2 embeddings, then BERTopic (UMAP to 5 dimensions, HDBSCAN, c-TF-IDF keywords). We compare it against KMeans.
  - With `TOPIC_EXPERIMENTS=1`, a small grid runs and every variant is logged to `data/experiments/topic_model.jsonl`.
  - We chose `min_topic_size=15`.
- **Trends:** topic × day features (volume, week-over-week growth, acceleration, moving-average z-score, author growth, community diversity, cross-platform).
  - The rule-based emerging score is compared with the three baselines from MS1 (popularity, week-over-week growth, MA z-score) and with a logistic regression.
  - Evaluation is a time-ordered backtest using precision@5.

Results, datasets, hyperparameters, model versions and next steps are in [docs/experiments.md](docs/experiments.md).

## 6. RAG pipeline (LLM track)

The knowledge base is a corpus of **papers**, separate from the daily trend data: NeurIPS / ICML / ICLR papers imported manually by the team and committed to git in `data/kb/raw/`, plus the arXiv papers collected by the pipeline. Papers are normalized, deduplicated (the conference version wins over its arXiv preprint), chunked (200-word windows, 40 overlap), embedded with MiniLM and stored in ChromaDB with their metadata (venue, year, title, url). If nothing changed since the last run, the collection is reused. Each run writes `retrieval_examples.json`. How to add your papers and the file format: [src/rag-indexer/README.md](src/rag-indexer/README.md).

The API uses the same retriever:

- `GET /api/search?q=` returns the top-k matching chunks.
- `GET /api/topics/{id}/explain` retrieves papers from the knowledge base for one topic's keywords. If `GEMINI_API_KEY` is set, it asks Gemini for a grounded explanation; otherwise it returns a placeholder explanation along with the evidence.

A worked query → context example is in [docs/rag.md](docs/rag.md).

## 7. App skeleton

The app implements the three screens from the MS1 mock-up with real backend calls:

1. **Emerging trends dashboard:** ranked cards with score, confidence, 7-day volume, week-over-week change, source coverage and a 28-day sparkline. Filters by research area.
2. **Topic detail:** growth curve by source, a "why is it rising" panel (RAG evidence plus optional LLM), representative posts, linked arXiv papers, communities and related topics.
3. **Researcher view:** re-ranks the topics for a persona and keeps a watchlist (in-memory for now).

There is also an evidence-search page that shows the RAG retrieval directly.

## 8. MS2 deliverables checklist

| Requirement | Where |
|---|---|
| Screenshot of running instances | `docs/evidence/screenshots/` (GCP VM `researchpulse-vm`, `docker compose ps`) |
| Dockerfiles + build instructions | `src/*/Dockerfile`, §3, `docs/setup_vm.md` |
| `pyproject.toml` (uv) per container | `src/*/pyproject.toml` + `uv.lock` |
| `docker-compose.yml`, one-command run | `docker-compose.yml`, `just run` |
| Pipeline docs + exact run instructions | this README, `docs/pipeline.md` |
| Evidence it works (logs + sample input → output) | `docs/evidence/<snapshot>/` (`just evidence`) |
| Data / version tracking | manifests, `docs/data_versioning.md` |
| RAG: chunking, vectorization, DB, retrieval example | `src/rag-indexer`, `docs/rag.md`, `retrieval_examples.json` |
| Ingestion/preprocessing + baseline model + experiment logs | `src/{data-collector,data-processor,model-training,trend-scoring}`, `docs/experiments.md`, `*.jsonl` |
| App mock-up + minimal working skeleton | `src/frontend-app/`, `src/api-service`, §7 |
| Solution and technical architecture (Lecture 12) | [`docs/architecture.md`](docs/architecture.md) |
| Interactive notebook (EDA) | [`notebooks/eda.ipynb`](notebooks/eda.ipynb) |
| Images in Artifact Registry, data and models in GCS | `just push-images`, `just gcs-push`, [`scripts/`](scripts/README.md) |
| Per-folder documentation | `README.md` in every folder |

## 9. Responsible data use

- We collect only public data: papers, public Kaggle and Hugging Face metadata, HN posts and comments, and aggregated Google Trends interest.
- Author names are replaced by salted SHA-256 hashes during preprocessing; raw usernames are never written past the raw layer.
- `.env` and all generated data are git-ignored.
- The synthetic sample is labelled `synthetic: true` and is never mixed into a warehouse that contains real data.
