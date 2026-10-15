# App design: solution and technical architecture

This follows the structure from AC215 Lecture 12 (App Design): **Solution Architecture** (Process →
Execution → State) shows the building blocks; **Technical Architecture** shows how containers, ports
and cloud services connect from development to deployment.

## 1. Problem → building blocks

ResearchPulse answers one question for researchers: *which AI/ML topics are still small but growing,
and why?* To answer it the app needs to:

1. collect public AI/ML activity every day: **arXiv** papers, **Meta Kaggle** (datasets, competitions,
   notebooks, forum topics), **Hugging Face** (models, datasets, daily papers), **Hacker News**
   discussion, and **Google Trends** search interest,
2. clean it and group the documents into topics,
3. score topics by how fast they are emerging across these sources,
4. explain each trend with evidence from a **paper knowledge base** (NeurIPS / ICML / ICLR papers
   plus arXiv), and show the ranking, evidence and explanation in a web app.

## 2. Solution architecture

### Process (people)

| Who | What they do |
|---|---|
| **Users** (researchers, students) | open the trends dashboard, filter by research area, open a topic to see its growth curve and evidence posts, ask *why is it rising?*, keep a watchlist |
| **Data scientists** | EDA in the notebook, topic-model experiments (BERTopic vs KMeans grid), trend-score backtests (precision@5), RAG retrieval checks |
| **Developers** | build and containerize the services, API and frontend; run the pipeline on the GCP VM; manage images and data versions |

### Execution (code)

| Block | Where | Interface |
|---|---|---|
| Interactive notebook (EDA) | `notebooks/eda.ipynb` | human, Jupyter |
| ML pipeline: data collector | `services/ingestion`: one module per source (HN implemented; arXiv, Kaggle, Hugging Face, Google Trends interfaces ready for teammates) | CLI / Docker Compose (one-shot job) |
| ML pipeline: data processor | `services/preprocessing` | CLI / Docker Compose |
| ML pipeline: model training | `services/topic_model` (BERTopic), `services/trends` (emerging score + backtest) | CLI / Docker Compose |
| ML pipeline: knowledge-base builder | `services/rag`: conference + arXiv papers → chunk → embed → ChromaDB | CLI / Docker Compose |
| Model deploy | the api loads the **latest versioned snapshot** of every stage (`data/<stage>/LATEST`); a new pipeline run = a new model version served on next request | file contract |
| Backend: API service | `services/api` (FastAPI) | HTTP :8000 |
| Backend: vector DB service | `chromadb/chroma:1.5.9` container | HTTP :8001 (internal :8000) |
| LLM | Gemini (optional, `GEMINI_API_KEY`) for evidence-grounded explanations | HTTPS |
| Frontend | `frontend/` (nginx + vanilla JS, 3 screens + search) | HTTP :8080 |

### State (source, data, models)

| Store | What it holds | Status |
|---|---|---|
| **Source control**: GitHub | code, Dockerfiles, `uv.lock`, configs, docs, evidence | ✅ |
| **Artifact registry**: Google Artifact Registry | the 7 container images, tagged `0.2.0` and `<git sha>` | ✅ script: `make push-images` |
| **Data store**: `data/` on the VM's persistent disk, mirrored to a **GCS bucket** | raw / processed snapshots, cumulative warehouse, Google Trends tables, uploaded paper files (`data/kb/raw/`), manifests, experiment logs | ✅ on disk; `make gcs-push` / `gcs-pull` |
| **Model artifacts** | `topics/<sid>/` (topic assignments, keywords, `embeddings.npy`, `embedder.joblib`), `trends/<sid>/` (scores, backtest, model version in manifest) | ✅ versioned by snapshot ID, synced to GCS |
| **Knowledge base**: ChromaDB | paper chunks (NeurIPS / ICML / ICLR + arXiv) + MiniLM embeddings + metadata (venue, year, title, url); source files in `data/kb/raw/` | ✅ persisted in `data/chroma_server` |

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
            TM --> TR["trends<br/>emerging score"]
            PRE -->|arXiv papers| RAG["rag<br/>papers · chunk · embed"]
        end
        subgraph BACK["Backend"]
            direction TB
            API["API service<br/>FastAPI :8000"]
            VDB["Vector DB service<br/>ChromaDB"]
        end
        LLM["LLM<br/>Gemini (optional)"]
        FE["Frontend<br/>nginx + JS :8080"]
    end

    subgraph STATE["STATE · source, data, models"]
        direction LR
        GH[("Source control<br/>GitHub")]
        GAR[("Artifact registry<br/>GAR images")]
        DATA[("Data store<br/>data/ snapshots ⇄ GCS")]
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
    KB -.->|uploaded paper files| RAG
    VDB --- KB
    PIPE --> DATA
    API --> DATA
    NB --> DATA
```

## 3. Technical architecture (GCP)

```mermaid
flowchart LR
    subgraph DEVS["Developers / data scientists"]
        IDE["IDE / CLI<br/>(VS Code, uv)"]
        JUP["Jupyter<br/>eda.ipynb"]
    end
    USER["User<br/>browser"]

    subgraph GCP["Google Cloud Platform · project researchpulse"]
        GAR[("Artifact Registry<br/>us-east1 · researchpulse/*")]
        GCS[("Cloud Storage bucket<br/>data/ snapshots + model artifacts")]
        GEM["Gemini API<br/>(optional)"]
        subgraph VM["Compute Engine VM · researchpulse-vm (e2-standard-2, Ubuntu 24.04)"]
            subgraph COMPOSE["docker compose · network researchpulse_default"]
                direction TB
                subgraph JOBS["one-shot pipeline jobs (exit 0 → next starts)"]
                    direction LR
                    I["ingestion"] --> P["preprocessing"] --> T["topic_model"] --> TRD["trends"]
                    P --> R["rag"]
                end
                C["chromadb<br/>:8000 → host :8001"]
                A["api (FastAPI)<br/>:8000"]
                F["frontend (nginx)<br/>:80 → host :8080"]
            end
            PD[("Persistent disk<br/>./data bind mount")]
        end
    end
    GH[("GitHub<br/>milestone2")]

    IDE -->|git push| GH
    GH -->|git clone · make run| VM
    IDE -->|make push-images · HTTPS 443| GAR
    GAR -->|make pull-images| COMPOSE
    USER -->|HTTP 8080| F
    F -->|/api → http://api:8000| A
    A -->|HTTP 8000| C
    R -->|HTTP 8000| C
    A -.->|HTTPS 443| GEM
    JOBS --> PD
    A --> PD
    C --> PD
    PD <-->|make gcs-push / gcs-pull| GCS
    I -->|HTTPS 443| EXT["HN Algolia · arXiv · Kaggle · Hugging Face · Google Trends"]
    JUP -.->|reads snapshots| GCS
```

| Component | Port / protocol | Notes |
|---|---|---|
| frontend (nginx) | host 8080 → container 80 | serves static app, proxies `/api`, `/docs`, `/health` to `api:8000` |
| api (FastAPI) | 8000 | Swagger at `/docs`; reads `data/` and queries ChromaDB |
| chromadb | host 8001 → container 8000 | persistent (`IS_PERSISTENT=TRUE`), data in `data/chroma_server` |
| pipeline jobs | none | one-shot; ordered with `depends_on: service_completed_successfully` |
| external APIs | HTTPS 443 | HN Algolia, arXiv API, Kaggle API (Meta Kaggle), Hugging Face Hub, Google Trends, Gemini |
| GAR / GCS | HTTPS 443 | `make push-images`, `make pull-images`, `make gcs-push`, `make gcs-pull` |

## 4. Lecture 12 checklist

| Lecture component | ResearchPulse | Status |
|---|---|---|
| Screenflow & wireframes | 3 screens from the MS1 mock-up, implemented in `frontend/` | ✅ |
| Process: users / data scientists / developers | §2 | ✅ |
| Interactive notebooks | `notebooks/eda.ipynb` (executed, outputs saved) | ✅ |
| ML pipeline: collector → processor → training → deploy | `ingestion → preprocessing → topic_model/trends`, `rag` builds the paper index, served by `api` | ✅ (HN collector live; 4 collectors pending from teammates) |
| LLMs | Gemini explanation endpoint (optional key) | 🟡 placeholder without key; MS3 |
| Frontend / backend / vector DB | `frontend`, `api`, `chromadb` | ✅ |
| Source control | GitHub | ✅ |
| Artifact registry | `make push-images` (GAR) | ✅ scripted |
| Data store / model store | `data/` snapshots + manifests, `make gcs-push` | ✅ scripted |
| Knowledge base | ChromaDB | ✅ |
| Secrets outside git | `.env` is git-ignored; never committed | ✅ |
| Kubernetes (GKE) for scaling | single VM for MS2 | ⏭ later milestone |
