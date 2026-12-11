# ResearchPulse: application design document (MS4)

This is the MS4 design document: the user interface, the architecture, how data and requests move through the
system, the API contract and the code organization. It is the short version that ties the pieces together; the
detailed diagrams and the GCP production setup are in [architecture.md](architecture.md), the MS1 / MS2
wireframes in [mockup.md](mockup.md), the assistant in [assistant.md](assistant.md), post search in
[post_search.md](post_search.md) and cold starts in [cold_start.md](cold_start.md).

**Contents:** [1. User interface](#1-user-interface) · [2. Solution architecture](#2-solution-architecture) ·
[3. Technical architecture](#3-technical-architecture) · [4. Data flow](#4-data-flow) ·
[5. Sequence diagrams](#5-sequence-diagrams) · [6. API contract](#6-api-contract) ·
[7. Code organization](#7-code-organization)

## 1. User interface

### 1.1 Wireframes

The four core screens were drawn in MS1 and refined in MS2 against the real pipeline output. The wireframes, with
the data each element comes from, are in **[mockup.md](mockup.md)**:

| Screen | Route | Wireframe | Purpose |
|---|---|---|---|
| Emerging trends (dashboard) | `#/` | [mockup.md §1](mockup.md#1-emerging-trends-dashboard) | ranked topic cards: label, P(grow) from the LSTM, 7-day volume, week-over-week growth, 28-day sparkline, research-area filter |
| Topic detail | `#/topic/:id` | [mockup.md §2](mockup.md#2-topic-detail) | growth curve by source, "why is it rising?" (retrieved papers + Gemini, with citations), representative posts, related topics |
| Researcher view | `#/researcher` | [mockup.md §3](mockup.md#3-researcher-view) | the same ranking re-weighted for a persona, watchlist |
| Search evidence | `#/search` | [mockup.md §4](mockup.md#4-search-evidence) | search the NeurIPS / ICML / ICLR paper knowledge base |

MS4 adds two screens. Their wireframes:

**Explore a term (`#/explore?q=…`)**

```
┌──────────────────────────────────────────────────────────────────────────────┐
│ ResearchPulse   Emerging trends  Explore a term  Researcher view  Search  …  │
├──────────────────────────────────────────────────────────────────────────────┤
│ Explore a term                                                               │
│ [ VLM                                   ] [Search]   try: decision models ·… │
│                                                                              │
│ 212 matching posts · peak week 2025-09-01 · last 12 weeks vs 12 before: 1.4× │
│ Show: (share of posts ▾)                                                     │
│  share │            ▁▃▅█▆▅▇                                                  │
│        │   ▁▁▂▁▂▃▂▃▅      ▆▇█   (weekly curve, stacked by HN / arXiv / HF)   │
│        └──────────────────────────── week                                    │
│ Topics these posts belong to:  small vision language models (32 %) · …       │
│ Example posts:  [HN] Show HN: tiny VLM on a phone · 2025-09-03 · 0.71        │
│                 [arXiv] …                                                    │
└──────────────────────────────────────────────────────────────────────────────┘
```

**Assistant (floating panel on every page)**

```
                                              ┌─────────────────────────────┐
                                              │ Assistant        New chat ✕ │
                                              ├─────────────────────────────┤
                                              │ What is trending this week? │
                                              │ Why is this topic rising?   │  ← suggestions
                                              │            How is VLM trending? (user)
                                              │ ⟳ Searching all posts for “VLM”   ← tool status
                                              │ ┌ weekly curve card ──────┐ │
                                              │ │ ▁▂▃▅▇  Open in Explore →│ │  ← card from the tool
                                              │ └─────────────────────────┘ │
                                              │ 212 posts mention “VLM” … [1]│ ← streamed answer
                                              │ [ ask a question…   ] [Send]│
                                              └─────────────────────────────┘
                                                                         (●) ← button, bottom right
```

### 1.2 Primary user flows

| Flow | Steps (screen → action) | API calls |
|---|---|---|
| **A. Find a rising topic and see why** (main flow) | dashboard → filter by research area → open a topic card → read the growth curve → "why is it rising?" loads below → back to the dashboard | `GET /api/trends?limit=50`, `GET /api/topics/{id}`, `GET /api/topics/{id}/explain` |
| **B. Explore any term** | Explore → type a term or click an example → weekly curve and example posts → open one of the topics the posts belong to | `GET /api/posts/search?q=…`, `GET /api/topics/{id}` |
| **C. Ask the assistant** | any page → open the assistant → ask or click a suggestion → watch the tool status and the streamed answer → click a card (topic link or "Open in Explore") | `POST /api/chat` (SSE), which calls the four tools in §6 |
| **D. Follow topics as a researcher** | Researcher view → pick a persona → re-ranked list → add to watchlist | `GET /api/trends`, `GET/POST/DELETE /api/watchlist` |
| **E. Check the evidence** | Search evidence → query the paper base → papers with venue, year, similarity | `GET /api/search?q=…` |

Each flow is covered by a Playwright end-to-end test in `src/frontend-app/e2e/app.spec.mjs` (16 tests).

### 1.3 Usability states

| State | What the user sees | Where |
|---|---|---|
| Loading | a placeholder ("Loading…", "Retrieving evidence…", "Searching posts…", a typing indicator in the assistant); after 4–5 s the app adds "Waking up the server – the first request after a quiet period can take up to a minute" | every screen |
| Error | `Could not load data: <status>`; on the topic page only the failed part shows "explanation unavailable", the rest stays usable; the assistant shows the error with a Retry button | every screen |
| Empty | "No topics in this area.", "No posts mention “…”.", a note when the paper base is empty | dashboard, Explore, evidence |
| No LLM | answers come from templates and are labelled "basic mode (no LLM)" | explanation, assistant |

Layout: desktop browsers are the target; the pages use a responsive grid, so they also work on a narrow window.

### 1.4 Screenshots of the running app (MS4)

Screenshots 1–4 were taken on 2026-11-30 from the deployed app on Cloud Run (researchpulse-frontend). Screenshots 5–6 were taken on 2026-12-01 from a **local run** (`just run` on a fresh clone: frontend on `http://localhost:8080`, api on `http://localhost:8000`), so they show the frontend and the api interacting end to end in the local environment. All files are in [`evidence/screenshots/`](evidence/screenshots/):

| Shows | File |
|---|---|
| Dashboard with the ranked topics | [`ms4_01_dashboard.png`](evidence/screenshots/ms4_01_dashboard.png) |
| Topic detail with the growth curve and the explanation with cited papers | [`ms4_02_topic_explain.png`](evidence/screenshots/ms4_02_topic_explain.png) |
| Explore a term: weekly curve and example posts | [`ms4_03_explore.png`](evidence/screenshots/ms4_03_explore.png) |
| Assistant answering with a card | [`ms4_04_assistant.png`](evidence/screenshots/ms4_04_assistant.png) |
| Local run (localhost:8080): assistant, step by step: the tool calls it made (post search, paper search, two topics) and the post-trend card | [`ms4_05_assistant_tools_and_card.png`](evidence/screenshots/ms4_05_assistant_tools_and_card.png) |
| Local run (localhost:8080): assistant, the streamed answer: topics and a cited paper ([3]) from the tool results | [`ms4_06_assistant_answer_cited.png`](evidence/screenshots/ms4_06_assistant_answer_cited.png) |

**Dashboard with the ranked topics**

![Dashboard with the ranked topics](evidence/screenshots/ms4_01_dashboard.png)

**Topic detail with the growth curve and the explanation with cited papers**

![Topic detail with the growth curve and the explanation with cited papers](evidence/screenshots/ms4_02_topic_explain.png)

**Explore a term: weekly curve and example posts**

![Explore a term: weekly curve and example posts](evidence/screenshots/ms4_03_explore.png)

**Assistant answering with a card**

![Assistant answering with a card](evidence/screenshots/ms4_04_assistant.png)

**Local run (localhost:8080): assistant, step by step: tool calls and the post-trend card** (question: "what is the trending for ai for finance this week")

![Assistant tool calls and post-trend card](evidence/screenshots/ms4_05_assistant_tools_and_card.png)

**Local run (localhost:8080): assistant, the streamed answer with a cited paper**

![Assistant answer with citation](evidence/screenshots/ms4_06_assistant_answer_cited.png)

## 2. Solution architecture

Following Lecture 12, the solution architecture has three parts. The full version, with every block and store, is
in [architecture.md §2](architecture.md#2-solution-architecture).

| Part | ResearchPulse |
|---|---|
| **Process** (people) | users (researchers, students) browse trends and ask why; data scientists run EDA, topic-model and LSTM experiments; developers build, test and deploy the containers |
| **Execution** (code) | ML pipeline `ingestion → preprocessing → topic_model → trends` plus `rag`; ML workflow on Vertex AI; FastAPI backend; React frontend; Gemini for explanations and the assistant |
| **State** (data, models, source) | one GCS bucket with versioned snapshots and manifests; ChromaDB paper index; W&B experiments; Artifact Registry images; GitHub |

The runtime view, from the browser to the data:

```mermaid
flowchart LR
  U["User<br/>browser"] --> FE["frontend<br/>React app served by nginx"]
  FE -->|"/api/* (same origin)"| API["api<br/>FastAPI"]
  API --> CACHE["in-memory snapshot<br/>trends · topics · warehouse · post embeddings"]
  API --> VDB["ChromaDB<br/>paper index"]
  API -.->|"explain · assistant"| LLM["Gemini<br/>(template if unavailable)"]
  CACHE -.->|"LATEST checked every minute"| GCS[("GCS bucket<br/>versioned snapshots")]
  PIPE["ML pipeline<br/>ingestion → preprocessing → topic_model → trends · rag"] --> GCS
```

## 3. Technical architecture

| Layer | Technology | Why |
|---|---|---|
| Frontend | React 18, React Router (hash routes), Recharts, built with Vite; nginx 1.27 serves the static build and proxies `/api` | components and hooks for five screens plus a stateful chat panel; static files keep the deployment the same as before |
| Backend | FastAPI + uvicorn, pydantic models, Server-Sent Events for the assistant | typed request validation and automatic OpenAPI docs at `/docs`; streaming without WebSockets |
| ML: topics | MiniLM embeddings (fastembed, ONNX) → BERTopic (UMAP + HDBSCAN + c-TF-IDF) | no PyTorch in the images; embeddings cached by post id |
| ML: trends | one LSTM shared by all topics, written in JAX + optax; baselines in scikit-learn | sequence model over 28 days of 7 features; small image |
| RAG | ChromaDB 1.5.9 (server locally, file-based index on Cloud Run), MiniLM fine-tuned on the paper base (trained in MS3, served by rag + api since MS4 on 2026-12-01, ONNX via fastembed) | evidence-grounded explanations with citations |
| LLM | Gemini 3.5 Flash on Vertex AI (service account) or with an API key locally; function calling for the assistant | the model never predicts, it only writes from retrieved data |
| Data | Parquet, JSONL, one GCS bucket; snapshot id + `manifest.json` + `LATEST` per stage | reproducible, versioned hand-off between containers |
| Packaging | one Docker image per container, `uv.lock` per container, docker compose locally | each stage has different dependencies; `just run` starts everything |
| Cloud | Cloud Run (api, frontend, nightly jobs), Vertex AI Pipelines and custom jobs, Cloud Scheduler + Workflows, Secret Manager, Cloud Logging | scale to zero, no key files in production |
| CI | GitHub Actions: ruff, ESLint, Vitest, pytest + pytest-cov, Playwright | every push and pull request is linted, built and tested |
| Tooling | `uv`, `just`, W&B | one command per task, tracked experiments |

**Design patterns**

| Pattern | Where | Benefit |
|---|---|---|
| Immutable versioned snapshots (snapshot id, manifest, `LATEST` pointer) | every pipeline stage, `rp_common/versioning.py` | any output traces back to its data, parameters and code; the api switches versions without a restart |
| Batch prediction | `trends` writes `trends.json`; the api only reads it | requests never run the LSTM; no training-serving skew in features |
| Shared storage as the only hand-off | all stages read and write the bucket (`rp_common/remote.py`) | the same images run under docker compose, Vertex AI and Cloud Run |
| Configuration as data, environment for secrets | `configs/pipeline.yaml` for parameters, environment variables for machine-specific values | one image everywhere; parameters recorded in manifests |
| Reverse proxy, single origin | nginx proxies `/api`, `/docs`, `/health` | no CORS; the browser knows one address |
| Graceful degradation | template answer when Gemini fails or is not configured; exact-phrase search without embeddings | the app keeps working in CI, locally and during outages |
| Stateless backend | the assistant receives the chat history with each request | any instance can answer; nothing to lose on scale-down |
| Tool-using agent with read-only tools | `api/chat.py` | Gemini can only call four read-only functions of the api, at most four rounds |
| Lazy cache plus warm-up | `api/warmup.py` | one download per snapshot; requests wait for the step they need instead of loading it twice |

## 4. Data flow

How data moves from the sources to the screen. Every arrow into or out of a stage goes through the GCS bucket as a
versioned snapshot `<stage>/<snapshot_id>/` with a `manifest.json`.

```mermaid
flowchart LR
  subgraph SRC["Ingestion · nightly"]
    HN["Hacker News<br/>(Algolia API)"]
    AX["arXiv API<br/>cs.AI · cs.LG"]
    HF["Hugging Face<br/>Daily Papers"]
  end
  ING["ingestion<br/>7-day lag · engagement refresh at 30 days · AI/ML filter · state per day"]
  RAW[("raw/&lt;sid&gt;<br/>*.jsonl")]
  PRE["preprocessing<br/>one schema · clean · dedup · hash authors"]
  WH[("warehouse/posts.parquet<br/>+ processed/&lt;sid&gt;")]
  TM["topic_model<br/>MiniLM → BERTopic"]
  TOP[("topics/&lt;sid&gt;<br/>doc_topics · topics.json · embeddings.npy")]
  TR["trends<br/>topic × day series → LSTM P(grow)"]
  TRD[("trends/&lt;sid&gt;<br/>trends.json · topic_daily · lstm.npz")]
  KB[("data/kb/raw<br/>NeurIPS · ICML · ICLR papers")]
  RAG["rag<br/>chunk → embed"]
  IDX[("rag/&lt;sid&gt;<br/>Chroma index")]
  API["api (FastAPI)<br/>loads the LATEST snapshot of each stage"]
  GEM["Gemini<br/>explanations · assistant"]
  FE["frontend (React)<br/>dashboard · topic · explore · assistant"]

  HN & AX & HF --> ING --> RAW --> PRE --> WH
  WH --> TM --> TOP --> TR
  WH --> TR --> TRD
  KB --> RAG --> IDX
  TRD & TOP & WH & IDX --> API
  API <-.-> GEM
  API -->|JSON / SSE| FE
```

| Step | Input | Output | When |
|---|---|---|---|
| ingestion | HN Algolia, arXiv API, Hugging Face API; `state/` (days already collected) | `raw/<sid>/{hackernews,arxiv,huggingface,hf_articles}.jsonl` | nightly (Cloud Scheduler → Workflows → Cloud Run Job) |
| preprocessing | `raw/LATEST` | `processed/<sid>/posts.parquet`, cumulative `warehouse/posts.parquet`, `rejected.parquet` with reasons | nightly, right after ingestion |
| topic_model | warehouse | `topics/<sid>/` topic per post, keywords, post embeddings | on demand (Vertex AI or `just pipeline`) |
| trends | warehouse + topics | `trends/<sid>/trends.json` (LSTM P(grow) per topic), `topic_daily.parquet`, `backtest.json`, `lstm.npz` | on demand, after topic_model |
| rag | paper files in `data/kb/raw/` | Chroma collection + `rag/<sid>/chroma/` | when the papers or the rag code change |
| api | `LATEST` of every stage, checked at most once a minute | REST + SSE responses | per request |
| frontend | `/api/*` | the screens in §1 | per page |

## 5. Sequence diagrams

### 5.1 Main flow: open a topic and ask why it is rising

```mermaid
sequenceDiagram
  autonumber
  actor U as User
  participant FE as Frontend (React, nginx)
  participant API as api (FastAPI)
  participant S as Snapshot cache
  participant R as Retriever (MiniLM + Chroma)
  participant G as Gemini

  U->>FE: click a topic card on the dashboard
  FE->>API: GET /api/topics/{id}
  API->>S: latest trends / topics / warehouse
  Note over API,S: cold instance: wait for the warm-up step that loads them
  S-->>API: topic rows
  API-->>FE: 200 {topic, trend, daily, posts, related_topics}
  FE-->>U: growth curve, posts, related topics, then "Retrieving evidence…"
  FE->>API: GET /api/topics/{id}/explain?k=5
  API->>R: query "Why are researchers discussing <top keywords>?"
  R-->>API: top-5 paper chunks (title, venue, year, url, similarity)
  alt papers found and an LLM is configured
    API->>G: generateContent (papers + topic stats, cite as [n])
    G-->>API: 3–4 sentences with [n] citations
  else no papers, no LLM, or Gemini error
    API-->>API: template text (llm_error set on an error)
  end
  API-->>FE: 200 {query, explanation, llm, evidence}
  FE-->>U: explanation with numbered papers
```

### 5.2 Assistant: one question

```mermaid
sequenceDiagram
  autonumber
  actor U as User
  participant FE as Chat widget
  participant API as api /api/chat
  participant G as Gemini
  participant T as Tools (api functions)

  U->>FE: "How is VLM trending?"
  FE->>API: POST /api/chat {messages (last 12), context {page, topic_id}}
  API-->>FE: SSE meta {llm}
  loop at most CHAT_MAX_STEPS (4) rounds
    API->>G: streamGenerateContent (history + tool declarations)
    G-->>API: functionCall search_posts("VLM")
    API-->>FE: SSE tool {name, args}
    API->>T: search_posts("VLM")
    T-->>API: weekly counts, peak, example posts
    API-->>FE: SSE card {type: post_trend, …}
    Note over API,G: the result goes back to Gemini as a functionResponse
  end
  G-->>API: answer text, in chunks
  API-->>FE: SSE text {delta} (repeated)
  API-->>FE: SSE done {llm, steps}
  FE-->>U: streamed answer + cards
```

Without Gemini (local, CI, e2e) a rule-based router picks the tool and a template writes the answer; the event
stream has the same shape. Details: [assistant.md](assistant.md).

## 6. API contract

All endpoints return JSON except `/api/chat`, which streams Server-Sent Events. Interactive docs (OpenAPI):
`http://localhost:8000/docs` locally, `/docs` on the deployed api. Full parameter and configuration reference:
[src/api-service/README.md](../src/api-service/README.md).

| Method | Path | Parameters | Response (main fields) | Errors |
|---|---|---|---|---|
| GET | `/health` | – | `{status, trends_snapshot, watchlist_writable}` | – |
| GET | `/api/meta` | – | per stage `{snapshot_id, created_at, metrics, code_version}` + `freshness` | – |
| GET | `/api/trends` | `limit` 1–100 (default 10) | `{asof, ranked_by: "lstm", topics: [{rank, topic_id, label, keywords, confidence, volume_7d, growth_wow, sparkline_28d, …}]}` | 503 before the first pipeline run |
| GET | `/api/topics/{id}` | path `id` | `{topic, trend, daily: [{day, posts, hn, arxiv, hf}], representative_posts, recent_posts, related_topics}` | 404 unknown id |
| GET | `/api/topics/{id}/explain` | `k` papers (default 5) | `{query, explanation, llm, llm_error?, evidence: [{similarity, title, venue, year, url, text}]}` | 404; an LLM failure returns the template, never a 500 |
| GET | `/api/search` | `q` ≥ 3 chars, `k` 1–20 | `{query, results: [same shape as evidence]}` | 422 |
| GET | `/api/posts/search` (MS4) | `q` 3–200 chars, `mode` hybrid / semantic / lexical, `min_sim` 0.2–0.95 (0.45), `k` 1–50 | `{query, semantic_available, matches, summary {mentions, peak_week, recent_vs_prior_share}, weekly: [{week, mentions, total, share, hn, arxiv, hf}], topics, posts}` | 422; 503 |
| POST | `/api/chat` (MS4) | body `{messages: [{role, content ≤ 4000 chars}] (1–40, last one from the user), context?: {page, topic_id}}` | SSE events: `meta {llm}`, `tool {name, args}`, `card {type: post_trend / topics / topic / papers, …}`, `text {delta}`, `done {llm, llm_error?, steps}` | 422 invalid body; 503 |
| GET | `/api/warmup` (MS4) | – | warm-up progress: ready flag, seconds per step, files downloaded | – |
| GET | `/api/watchlist` | – | `{topic_ids}` | – |
| POST / DELETE | `/api/watchlist/{id}` | path `id` | the updated watchlist | 403 unless `WATCHLIST_WRITE=true` |

## 7. Code organization

The repository separates **frontend**, **backend** and **data science** code; each container has its own
`Dockerfile`, `pyproject.toml` / `uv.lock` (or `package.json`), `tests/` and `README.md`.

```
src/
├── frontend-app/        FRONTEND   React app (src/pages, src/components, src/chat, src/lib), nginx template, e2e/ (Playwright)
├── api-service/         BACKEND    FastAPI: api/main.py (REST), chat.py (assistant), post_search.py, warmup.py; tests/
├── data-collector/      DATA SCI   ingestion: one module per source
├── data-processor/      DATA SCI   preprocessing: normalize, clean, dedup, hash authors
├── model-training/      DATA SCI   topic_model: MiniLM + BERTopic
├── trend-scoring/       DATA SCI   trends: LSTM, baselines, backtest, W&B sweep
├── rag-indexer/         DATA SCI   rag: paper knowledge base → Chroma
├── embedding-tuner/     DATA SCI   MiniLM fine-tuning on the paper base
├── ml-workflow/         DATA SCI   Vertex AI pipeline + custom jobs
└── shared/rp_common/    SHARED     config, snapshot versioning, bucket I/O, embeddings, logging, W&B
notebooks/               DATA SCI   EDA on the pipeline data
configs/pipeline.yaml               every stage's parameters
docker-compose.yml · justfile       run everything locally with one command
scripts/                            deploy, smoke and e2e scripts
.github/workflows/ci.yml            CI: lint, build, test, e2e
docs/                               design, experiments, monitoring, evidence
```

Rules the code follows:

- The frontend talks to the backend only through `/api/*` (`src/frontend-app/src/api.js` holds every call).
- The backend only reads pipeline outputs; it never trains or writes data (the watchlist is the only state, in memory).
- Pipeline stages talk to each other only through versioned snapshots in the bucket.
- Logic is kept in pure functions where possible, so it can be unit-tested without the network
  (`src/frontend-app/src/lib/`, the collectors' helpers, the trends label code).
