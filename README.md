# ResearchPulse: Early Detection of Emerging AI/ML Research Trends

**AC215 Milestone 2: MLOps infrastructure** · Haoyang Yu, Esther Li, Bernice Yuan, Jialing Deng

ResearchPulse collects public AI/ML discussion from Reddit, X and Hacker News. It groups posts into semantic topics and ranks the topics that are small now but growing. Each trend comes with the evidence posts behind it.

MS2 delivers a reproducible, containerized pipeline. One command runs everything:

```
ingestion → preprocessing → topic_model (baseline) → trends (baseline) ─┐
                               └──────────→ rag (chunk → embed → ChromaDB) ┴→ api (FastAPI) → frontend
```

```bash
make run        # = docker compose up --build  (pipeline runs start-to-finish, then the app starts)
```

Open http://localhost:8080 for the app and http://localhost:8000/docs for the API (Swagger).

We built both tracks of the milestone. The core of the project is a non-LLM pipeline: ingestion, preprocessing, then a baseline topic model and trend model. The LLM explanation layer needs retrieval, so we also built a RAG pipeline: chunking, vectorization, ChromaDB, and an end-to-end retrieval example.

---

## 1. Repository layout

```
.
├── docker-compose.yml          # the whole pipeline + app, one command
├── Makefile                    # make run | pipeline | app | logs | evidence | test | local
├── .env.example                # API keys & switches (copy to .env, never commit .env)
├── configs/pipeline.yaml       # every stage's parameters (recorded in each manifest)
├── libs/rp_common/             # shared lib: snapshot ids, manifests, logging, embeddings
├── services/
│   ├── ingestion/              # Reddit (PRAW) · X (tweepy) · Hacker News (Algolia) → raw jsonl
│   ├── preprocessing/          # normalize · validate · clean · language filter · dedup · hash authors → parquet
│   ├── topic_model/            # fastembed MiniLM embeddings → BERTopic (UMAP+HDBSCAN+c-TF-IDF) | KMeans
│   ├── trends/                 # topic×day features → rule score, 3 baselines, logistic regression, backtest
│   ├── rag/                    # chunk → embed → ChromaDB + retrieval demo
│   └── api/                    # FastAPI backend for the app
│       (each: Dockerfile + pyproject.toml + uv.lock + src/)
├── frontend/                   # static app (3 screens from MS1) served by nginx, proxies /api
├── data/sample/                # SYNTHETIC sample (offline demo + known ground truth)
├── scripts/                    # make_sample_data.py · run_local.sh · collect_evidence.sh
├── tests/                      # unit tests (make test)
└── docs/                       # setup_vm.md · pipeline.md · data_versioning.md · rag.md · experiments.md · evidence/
```

## 2. Containers

| Container | Input | Output (`data/<stage>/<snapshot_id>/`) | Key libraries |
|---|---|---|---|
| `ingestion` | Reddit / X / HN APIs, or `data/sample` | `raw/…/{reddit,x,hn}.jsonl` | praw, tweepy, urllib |
| `preprocessing` | raw snapshot | `processed/…/posts.parquet`, `rejected.parquet`, plus the cumulative `warehouse/posts.parquet` | pandas, pyarrow, langdetect |
| `topic_model` | warehouse | `topics/…/{doc_topics.parquet, topics.json, embeddings.npy}` | fastembed (ONNX MiniLM), BERTopic, UMAP, HDBSCAN |
| `trends` | warehouse + topics | `trends/…/{topic_daily.parquet, trends.json, backtest.json}` | pandas, scikit-learn |
| `rag` | warehouse + topics | ChromaDB collection + `rag/…/{chunks.parquet, retrieval_examples.json}` | chromadb, fastembed |
| `chromadb` | n/a | vector DB server (`chromadb/chroma:1.5.9`) | n/a |
| `api` | latest snapshots + ChromaDB | REST API on :8000 | FastAPI, uvicorn |
| `frontend` | `/api/*` | web app on :8080 | nginx, vanilla JS |

Each Python container has its own `pyproject.toml` and `uv.lock`, and installs with `uv sync --locked` in its Dockerfile. All images build from the repo root as the build context, so they can share `libs/rp_common`.

The pipeline containers are one-shot jobs. Each one starts only after the previous one has `service_completed_successfully`, so `docker compose up` always runs the stages in order.

## 3. Quick start

Full GCP VM walkthrough: [docs/setup_vm.md](docs/setup_vm.md).

```bash
git clone <repo> researchpulse && cd researchpulse && git checkout milestone2
make setup                 # creates .env from .env.example; add Reddit keys if you have them
make run                   # build + run pipeline + start app   (first build ≈ 5–8 min)
make logs                  # follow all container logs
make evidence              # copy logs + outputs of this run into docs/evidence/<snapshot_id>/
make pipeline              # collect again → new snapshot (run daily to grow the time series)
make stop
```

Data sources depend on what `.env` contains:

| `.env` | What gets collected |
|---|---|
| nothing | Hacker News (no key needed). If HN is unreachable, the synthetic sample |
| `REDDIT_CLIENT_ID/SECRET` | Reddit + HN |
| `X_BEARER_TOKEN` | adds X |
| `INGESTION_MODE=sample` | synthetic sample only (offline demo) |

Reddit app approval is pending under Reddit's Responsible Builder Policy. The Reddit collector is implemented and turns on as soon as the keys are added.

Without Docker (debugging): `make local` runs every stage in its own uv venv. It uses the TF-IDF embedding fallback, so no model download is needed.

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

Posts are chunked into 120-word windows with 30 words of overlap. Chunks are embedded with MiniLM and stored in a ChromaDB collection along with their metadata (platform, community, day, topic ID, url). Each run executes `rag.example_queries` and writes the results to `retrieval_examples.json`.

The API uses the same retriever:

- `GET /api/search?q=` returns the top-k matching chunks.
- `GET /api/topics/{id}/explain` retrieves evidence for one topic. If `GEMINI_API_KEY` is set, it asks Gemini for a grounded explanation; otherwise it returns a placeholder explanation along with the evidence.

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
| Dockerfiles + build instructions | `services/*/Dockerfile`, `frontend/Dockerfile`, §3, `docs/setup_vm.md` |
| `pyproject.toml` (uv) per container | `services/*/pyproject.toml` + `uv.lock` |
| `docker-compose.yml`, one-command run | `docker-compose.yml`, `make run` |
| Pipeline docs + exact run instructions | this README, `docs/pipeline.md` |
| Evidence it works (logs + sample input → output) | `docs/evidence/<snapshot>/` (`make evidence`) |
| Data / version tracking | manifests, `docs/data_versioning.md` |
| RAG: chunking, vectorization, DB, retrieval example | `services/rag`, `docs/rag.md`, `retrieval_examples.json` |
| Ingestion/preprocessing + baseline model + experiment logs | `services/{ingestion,preprocessing,topic_model,trends}`, `docs/experiments.md`, `*.jsonl` |
| App mock-up + minimal working skeleton | `frontend/`, `services/api`, §7 |

## 9. Responsible data use

- We collect only public posts and comments.
- Author names are replaced by salted SHA-256 hashes during preprocessing; raw usernames are never written past the raw layer.
- `.env` and all generated data are git-ignored.
- The synthetic sample is labelled `synthetic: true` and is never mixed into a warehouse that contains real data.
