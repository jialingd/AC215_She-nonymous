# ResearchPulse: Early Detection of Emerging AI/ML Research Trends

**AC215 Milestone 2: MLOps infrastructure** · Haoyang Yu, Esther Li, Bernice Yuan, Jialing Deng

ResearchPulse collects public AI/ML activity from Hacker News, arXiv and Hugging Face. It groups the documents into semantic topics and ranks the topics that are small now but likely to grow, using an LSTM trained on every topic's daily history. Each trend is explained with evidence retrieved from a knowledge base of NeurIPS, ICML and ICLR papers.

MS2 delivers a reproducible, containerized pipeline. One command runs everything:

```mermaid
flowchart TB
    SRC["<b>data sources</b><br/>Hacker News · arXiv<br/>Hugging Face (Daily Papers)"]
    SRC --> ING["<b>ingestion</b><br/>raw/{sid}/*.jsonl"]
    ING --> PRE["<b>preprocessing</b><br/>normalize · clean · dedup · hash authors<br/>warehouse/posts.parquet"]
    PRE --> TM["<b>topic_model</b><br/>MiniLM → BERTopic<br/>topics/{sid}"]
    TM --> TR["<b>trends</b><br/>LSTM ranking + baselines · backtest<br/>trends/{sid}"]
    RAG["<b>rag</b><br/>paper knowledge base<br/>chunk · embed"]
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
successfully, and each writes a versioned snapshot `<stage>/{sid}/` with a `manifest.json`.
Green boxes are long-running services. **All containers share one Google Cloud Storage bucket**
(`DATA_BUCKET`): every stage pulls its inputs from the bucket and pushes its outputs back, and the api
reads the latest snapshots from it (see §4). Detailed design: [docs/architecture.md](docs/architecture.md)
(solution and technical architecture) and [docs/pipeline.md](docs/pipeline.md).

```bash
just run   # = docker compose up --build (pipeline runs start-to-finish, then the app starts)
```

Open http://localhost:8080 for the app and http://localhost:8000/docs for the API (Swagger).

We built both tracks of the milestone. The core of the project is a non-LLM pipeline: ingestion, preprocessing, a topic model and an LSTM trend model compared against baselines. The LLM explanation layer needs retrieval, so we also built a RAG pipeline: chunking, vectorization, ChromaDB, and an end-to-end retrieval example.

All data is real public API data. There is no synthetic or offline sample data in the pipeline.

---

Open items and the plan for MS3 are tracked in [TODO.md](TODO.md).

## Where to find what

| I want to… | Go to |
|---|---|
| understand the app design (Process / Execution / State, ports, GCP services) | [docs/architecture.md](docs/architecture.md) |
| see the data exploration behind our preprocessing and modelling choices | [notebooks/eda.ipynb](notebooks/eda.ipynb) |
| read about one container (inputs, outputs, settings, how to run it alone) | the `README.md` in each folder: [ingestion](src/data-collector/README.md) · [preprocessing](src/data-processor/README.md) · [topic_model](src/model-training/README.md) · [trends](src/trend-scoring/README.md) · [rag](src/rag-indexer/README.md) · [api](src/api-service/README.md) · [frontend](src/frontend-app/README.md) |
| add papers to the RAG knowledge base | [data/README.md](data/README.md#kbraw-paper-knowledge-base-for-rag) |
| change a parameter | [configs/](configs/README.md) |
| reproduce a run / see evidence | [docs/](docs/README.md), [scripts/](scripts/README.md) |
| understand the shared library | [src/shared/](src/shared/README.md) |

## 1. Repository layout

```
.
├── docker-compose.yml      # the whole pipeline + app, one command (all containers share one GCS bucket)
├── docker-compose.gar.yml  # same stack, images pulled from Artifact Registry (just run-gar)
├── justfile                # just run | pipeline | app | logs | evidence | test | local
├── .env.example            # API keys, DATA_BUCKET & switches (copy to .env, never commit .env)
├── secrets/                # service-account key(s) for GCS (git-ignored, never committed)
├── configs/pipeline.yaml   # every stage's parameters (recorded in each manifest)
├── src/                    # one folder per container (course template layout)
│   ├── data-collector/     # ingestion: Hacker News · arXiv · Hugging Face Daily Papers → raw jsonl
│   ├── data-processor/     # preprocessing: normalize · validate · clean · language filter · dedup · hash authors → parquet
│   ├── model-training/     # topic_model: fastembed MiniLM embeddings → BERTopic (UMAP+HDBSCAN+c-TF-IDF) | KMeans
│   ├── trend-scoring/      # trends: topic×day series → LSTM (primary) vs rule score, 3 MS1 baselines, logistic regression; backtest
│   ├── rag-indexer/        # rag: paper knowledge base (NeurIPS / ICML / ICLR files) → chunk → embed → ChromaDB
│   ├── api-service/        # api: FastAPI backend for the app
│   ├── frontend-app/       # frontend: static app (3 screens from MS1) served by nginx, proxies /api
│   ├── shared/             # shared lib rp_common: snapshot ids, manifests, GCS data store, logging, embeddings
│   ├── mcp-service/        # placeholder (later milestone)
│   ├── model-deploy/       # placeholder (later milestone)
│   ├── ml-workflow/        # placeholder (later milestone; MS2 orchestration = docker compose)
│   └── deployment/         # placeholder (later milestone; MS2 = scripts/push_images.sh, sync_gcs.sh)
│   (each container: Dockerfile + pyproject.toml + uv.lock + <package>/ + tests/ + README.md)
├── notebooks/              # eda.ipynb: interactive EDA notebook on the real pipeline data
├── data/kb/raw/            # RAG knowledge base: conference paper files (committed to git)
├── scripts/                # run_local.sh · collect_evidence.sh · push_images.sh · sync_gcs.sh · eval_hn_filter.py
└── docs/                   # architecture.md · setup_vm.md · pipeline.md · data_versioning.md · rag.md · experiments.md · evidence/
```

## 2. Containers

| Container | Input | Output (`data/<stage>/<snapshot_id>/`) | Key libraries |
|---|---|---|---|
| `ingestion` | HN Algolia / arXiv / Hugging Face Hub APIs (+ HN progress `state/` from the bucket) | `raw/…/{hackernews,arxiv,huggingface}.jsonl` | urllib, fastembed (semantic AI/ML check of HN titles) (+ the collectors' libraries as they land) |
| `preprocessing` | raw snapshot | `processed/…/posts.parquet`, `rejected.parquet`, plus the cumulative `warehouse/posts.parquet` | pandas, pyarrow, langdetect |
| `topic_model` | warehouse | `topics/…/{doc_topics.parquet, topics.json, embeddings.npy}` | fastembed (ONNX MiniLM), BERTopic, UMAP, HDBSCAN |
| `trends` | warehouse + topics | `trends/…/{topic_daily.parquet, trends.json, backtest.json}` | JAX + optax (LSTM), pandas, scikit-learn |
| `rag` | NeurIPS / ICML / ICLR paper files in `data/kb/raw/` | ChromaDB collection + `rag/…/{papers.parquet, chunks.parquet, retrieval_examples.json}` | chromadb, fastembed |
| `chromadb` | n/a | vector DB server (`chromadb/chroma:1.5.9`) | n/a |
| `api` | latest snapshots + ChromaDB | REST API on :8000 | FastAPI, uvicorn |
| `frontend` | `/api/*` | web app on :8080 | nginx, vanilla JS |

Each Python container has its own `pyproject.toml` and `uv.lock`, and installs with `uv sync --locked` in its Dockerfile. All images build from the repo root as the build context, so they can share `src/shared` (the `rp_common` package, which also holds the GCS client every container uses).

The pipeline containers are one-shot jobs. Each one starts only after the previous one has `service_completed_successfully`, so `docker compose up` always runs the stages in order.

## 3. Quick start

Full GCP VM walkthrough: [docs/setup_vm.md](docs/setup_vm.md).

Commands are run with [`just`](https://just.systems) (install: `sudo apt-get install -y just`, `brew install just`, or `uv tool install rust-just`); `just` alone lists every recipe. Without `just`, use the `docker compose` commands it wraps (see the `justfile`).

```bash
git clone <repo> researchpulse && cd researchpulse && git checkout milestone2
just setup      # creates .env and secrets/; set DATA_BUCKET, put the service-account key in secrets/ (docs/setup_vm.md)
just run        # build + run pipeline + start app (first build ≈ 5–10 min; first HN backfill 30–60 min)
just logs       # follow all container logs
just evidence   # copy logs + outputs of this run into docs/evidence/<snapshot_id>/
just import-arxiv  # once: arXiv history 2023-09 → 2026-09 from the CSV (scripts/arxiv/README.md)
just pipeline   # collect again → new snapshot (run nightly to grow the time series: just schedule)
just stop
```

Data sources (one collector module each in `src/data-collector/ingestion/sources/`):

| Source | Status | `.env` |
|---|---|---|
| Hacker News | ✅ implemented (details below) | none |
| arXiv | ✅ implemented: history imported once, then nightly (details below) | none |
| Hugging Face | ✅ implemented for MS2: Daily Papers only, history imported once, then nightly (details below); models / datasets are implemented but switched off for MS2 (`kinds: [paper]`), to be turned on in MS3 | `HF_TOKEN` (optional) |

All three sources are collected in MS2 (Hugging Face: Daily Papers only).

**How arXiv is collected** ([src/data-collector/README.md](src/data-collector/README.md#arxiv-collection-logic)): every cs.AI or cs.LG paper (cross-lists count) by the UTC day of its first version, metadata only. The history 2023-09-01 → 2026-09-01 (213,374 papers) is imported once from a CSV with `just import-arxiv`; after that each nightly run fetches the day that has just turned 30 days old, the same lag as Hacker News, so both sources end on the same day.

**How Hugging Face is collected** ([src/data-collector/README.md](src/data-collector/README.md#hugging-face-collection-logic)): Daily Papers only in MS2 (`kinds: [paper]`; the models / datasets collector is implemented but switched off). One `/api/daily_papers` request per day; `created_at` is the day the paper hit the HF feed. The history 2023-09-01 → the 30-day lag boundary is imported once from the backfill with `just import-huggingface`, which also marks those days done in `state/huggingface_days.json`; after that each nightly run fetches the days not done yet up to 30 days ago, normally the one day that has just turned 30 days old, so all three sources end on the same day. With an empty state nothing is collected, so a run never starts a multi-year backfill by accident. A few keyword searches add long-tail papers the daily feed misses. HF papers are an **attention signal, not topic volume**: they are already arXiv papers in the warehouse, so the trend features count them only in the `hf` / `hf_upvotes` columns and the topic model leaves them out of its fit.

**How Hacker News is collected** (full logic in [src/data-collector/README.md](src/data-collector/README.md#hacker-news-collection-logic)):

- **Stories only** (no comment texts). Popularity = points, comment count, the story's points percentile within its day, and its rank that day.
- **Window:** stories from **2023-09-01 (`start_date`, the same first day as arXiv and Hugging Face) up to 30 days ago**, so points and comments have settled. The first run backfills from `start_date`; every nightly run adds the one day that has just turned 30 days old, and any missing day since `start_date` is caught up.
- **AI/ML filter** (first matching rule wins): the story links to an AI research venue, an AI lab or any `*.ai` site; or to an arXiv paper with an AI/ML category; or its title / link contains an AI/ML keyword; or its title is semantically close to AI/ML descriptions (MiniLM cosine ≥ 0.45). Any link type is allowed (papers, blogs, news, GitHub, Ask/Show HN).
- **Day-relative popularity tiers:** the top 5 % and the 75th–95th percentile of each day are all kept; the lower 75 % are sampled at 20 % with `sample_weight = 5`, so weighted counts still estimate the true volume.

Without Docker (debugging): `just local` runs every stage in its own uv venv on real API data, with TF-IDF embeddings so no model download is needed.

### GCP: Cloud Storage (shared data store) and Artifact Registry

**Data and models live in one GCS bucket that every container reads and writes**, like the course's
shared-bucket pattern:

```
gs://<project>-researchpulse-data/data/
├── state/hackernews_days.json   ← ingestion (HN days done)
├── raw/<sid>/ · raw/LATEST      ← ingestion
├── processed/<sid>/ · warehouse/posts.parquet   ← preprocessing
├── topics/<sid>/                ← topic_model (model artifacts)
├── trends/<sid>/                ← trends (LSTM ranking, backtest)
├── rag/<sid>/ · kb/raw/         ← rag (paper files + index metadata)
└── experiments/*.jsonl          ← experiment logs
```

Each stage pulls the objects it needs into its local working copy (`./data`, a cache), runs, and pushes its
outputs back (`src/shared/rp_common/remote.py`); the api checks the bucket's `LATEST` pointers every minute.
So the containers do not depend on sharing a disk. Containers authenticate as the **`data-service-account`**
(role *Storage Object Admin* on the bucket) through its key in `secrets/`, mounted at `/secrets`
(`GOOGLE_APPLICATION_CREDENTIALS` in `.env`); see [docs/setup_vm.md](docs/setup_vm.md). Without `DATA_BUCKET`
everything stays in the local `./data` folder.

```bash
just gcs-push      # once: create the bucket and upload an existing local data/ (e.g. a finished HN backfill)
just gcs-pull      # copy the whole bucket into data/ (e.g. for the notebook)
just push-images   # build the 7 images and push them to Artifact Registry (:0.2.0 and :<git sha>)
just run-gar       # on any VM: pull those images and run without building
```

**Where the MS2 images are:** the images of commit `663ebae` (tags `0.2.0` and `663ebae`) were pushed to
`us-east1-docker.pkg.dev/researchpulse-511821/researchpulse` (Bernice's own GCP project, because her account has no
Artifact Registry permission in the shared project `unique-voice-511517-b8`; screenshots in
`docs/evidence/screenshots/`). The team repository named in `.env.example` is still empty until an owner of the shared
project grants push access; teammates can build from source with `just run`, which does not need the registry.

See [scripts/README.md](scripts/README.md) and [docs/architecture.md](docs/architecture.md#3-technical-architecture-gcp).

## 4. Data versioning

Every pipeline run gets one snapshot ID, for example `20261013T191658Z-eb705d`. Each stage writes `<stage>/<snapshot_id>/manifest.json` (in the bucket and in the local cache) with:

- the parameters used
- the SHA-256 and row count of every output file
- the parent snapshot and file hashes it consumed
- the image version and git commit

`<stage>/LATEST` points to the newest snapshot. Set `SNAPSHOT_ID=<id>` to re-run any downstream stage on an exact data version. The API exposes all of this at `GET /api/meta`.

See [docs/data_versioning.md](docs/data_versioning.md), which also covers the optional DVC + GCS remote.

## 5. Models and experiments (non-LLM track)

- **Topics:** 384-dimensional all-MiniLM-L6-v2 embeddings, then BERTopic (UMAP to 5 dimensions, HDBSCAN, c-TF-IDF keywords). KMeans is the simpler baseline. With `TOPIC_EXPERIMENTS=1`, a small grid runs and every variant is logged to `data/experiments/topic_model.jsonl` (generated, git-ignored; `just evidence` copies it to `docs/evidence/<snapshot_id>/`).
- **Trends, primary model: LSTM.** One LSTM is shared by all topics (each topic alone is too short a series). It reads the last 28 days of a topic (volume, engagement, authors, share of the day's posts, per-source counts) and outputs the probability that the topic's next-7-day volume will be ≥ 1.3× its last 7 days. `trends.json` and the dashboard are ranked by this probability. If there is not enough history to train it yet, the ranking falls back to the rule score and `trends.json` says so (`ranked_by`).
- **Baselines** it is compared with: the three MS1 baselines (popularity, week-over-week growth, moving-average z-score), engagement, a hand-made rule score, and a logistic regression on topic × day features.
- **Evaluation:** time-ordered backtest (first 60 % of as-of dates train, the rest test, with a 7-day embargo for the LSTM), metric precision@5.

Datasets, hyperparameters, results and next steps are in [docs/experiments.md](docs/experiments.md).

## 6. RAG pipeline (LLM track)

The knowledge base is a corpus of **papers**, separate from the daily trend data: NeurIPS / ICML / ICLR papers imported manually by the team and committed to git in **`data/kb/raw/`**. The arXiv papers collected by the pipeline are a trend signal only and are not indexed, so the index stays the same across nightly runs. Papers are normalized, filtered to the venues in `rag.venues`, deduplicated, chunked (200-word windows, 40 overlap), embedded with MiniLM and stored in ChromaDB with their metadata (venue, year, title, url). If nothing changed since the last run, the collection is reused. Each run writes `retrieval_examples.json`. How to add your papers and the file format: [src/rag-indexer/README.md](src/rag-indexer/README.md).

If the knowledge base is empty (no files in `data/kb/raw/`), `rag` logs a warning and finishes without an index; the app keeps working and says that no papers are available yet.

The API uses the same retriever:

- `GET /api/search?q=` returns the top-k matching chunks.
- `GET /api/topics/{id}/explain` retrieves papers from the knowledge base for one topic's keywords. If `GEMINI_API_KEY` is set, it asks Gemini for a grounded explanation; otherwise it returns a placeholder explanation along with the evidence.

Design details: [docs/rag.md](docs/rag.md).

## 7. App skeleton

The app implements the three screens from the MS1 mock-up with real backend calls. Wireframes and the design refinements of MS2: [docs/mockup.md](docs/mockup.md).

1. **Emerging trends dashboard:** cards ranked by the LSTM, with P(grow), rule score, 7-day volume, week-over-week change, source coverage and a 28-day sparkline. Filters by research area.
2. **Topic detail:** growth curve by source, a "why is it rising" panel (RAG evidence plus optional LLM), representative posts, linked arXiv papers, communities and related topics.
3. **Researcher view:** puts the topics of a persona's research area first and keeps a watchlist (in-memory for now).

There is also an evidence-search page that shows the RAG retrieval directly.

## 8. MS2 deliverables checklist

| Requirement | Where |
|---|---|
| Screenshot of running instances | `docs/evidence/screenshots/` (GCP VM `researchpulse-vm`, `docker compose ps -a`) |
| Dockerfiles + build instructions | `src/*/Dockerfile`, §3, `docs/setup_vm.md` |
| `pyproject.toml` (uv) per container | `src/*/pyproject.toml` + `uv.lock` |
| `docker-compose.yml`, one-command run | `docker-compose.yml`, `just run` |
| Pipeline docs + exact run instructions | this README, `docs/pipeline.md` |
| Evidence it works (logs + sample input → output) | `docs/evidence/<snapshot>/` (`just evidence`) |
| Data / version tracking | manifests, `docs/data_versioning.md` |
| RAG: chunking, vectorization, DB, retrieval example | `src/rag-indexer`, `docs/rag.md`, `retrieval_examples.json` |
| Ingestion/preprocessing + model + experiment logs | `src/{data-collector,data-processor,model-training,trend-scoring}`, `docs/experiments.md`, [`docs/evidence/20261020T064206Z-05709d/`](docs/evidence/20261020T064206Z-05709d/) (`topic_model.jsonl`, `trends.jsonl`, `backtest.json`) |
| App mock-up + minimal working skeleton | [docs/mockup.md](docs/mockup.md), `src/frontend-app/`, `src/api-service`, §7 |
| Solution and technical architecture (Lecture 12) | [`docs/architecture.md`](docs/architecture.md) |
| Interactive notebook (EDA) | [`notebooks/eda.ipynb`](notebooks/eda.ipynb) |
| Images in Artifact Registry, data and models in GCS | every container reads/writes the GCS bucket (`DATA_BUCKET`, `rp_common/remote.py`); `just push-images`; [`scripts/`](scripts/README.md) |
| Per-folder documentation | `README.md` in every folder |

## 9. Responsible data use

- We collect only public data: HN stories (no comment texts), arXiv papers and public Hugging Face metadata.
- Author names are replaced by salted SHA-256 hashes during preprocessing; raw usernames are never written past the raw layer.
- `.env`, `secrets/` (service-account keys) and all generated data are git-ignored; only the curated paper files in `data/kb/raw/` are committed.
- The containers' service account has only *Storage Object Admin* on the data bucket (least privilege).
