# api: backend API service (FastAPI)

Serves the pipeline outputs to the frontend. It only reads **versioned outputs**
(`data/<stage>/LATEST`), so the app always shows one consistent snapshot, and a new pipeline run is
picked up automatically. This is the "model deploy" step of our pipeline.

## Endpoints

| Method | Path | Used by | Returns |
|---|---|---|---|
| GET | `/health` | monitoring | liveness + loaded snapshot |
| GET | `/api/meta` | debugging, data versions | snapshot IDs and manifest summaries per stage |
| GET | `/api/trends?limit=10` | screen 1, dashboard | topic cards ranked by the LSTM (`ranked_by`, `confidence` = LSTM P(grow), `rule_score`, volume, growth, sparkline) |
| GET | `/api/topics/{topic_id}` | screen 2, topic detail | daily growth by source (`hn`, `arxiv`, `hf`), representative posts, papers, communities, related topics |
| GET | `/api/topics/{topic_id}/explain?k=5` | screen 2, *why is it rising* | papers retrieved from the knowledge base (NeurIPS / ICML / ICLR) for the topic's keywords + explanation (Gemini if `GEMINI_API_KEY`, otherwise a template); empty evidence and a note while `data/kb/raw/` has no papers |
| GET | `/api/search?q=…&k=5` | search page | paper retrieval from ChromaDB (empty list while the knowledge base is empty) |
| GET / POST / DELETE | `/api/watchlist[/{topic_id}]` | screen 3, researcher view | watchlist (in memory for MS2) |

Interactive docs: http://localhost:8000/docs (also proxied by the frontend at `:8080/docs`).
If the pipeline has not finished yet, data endpoints return `503 No '<stage>' data yet`.

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `DATA_BUCKET` | from `.env` | shared GCS bucket: the api checks each stage's `LATEST` there every minute and downloads the snapshot's files into `DATA_ROOT` |
| `GOOGLE_APPLICATION_CREDENTIALS` | `/secrets/data-service-account.json` | service-account key for the bucket |
| `DATA_ROOT` | `/app/data` | local cache of the snapshots |
| `CHROMA_HOST`, `CHROMA_PORT` | `chromadb`, `8000` | vector DB service |
| `EMBEDDING_BACKEND` | `fastembed` | must match the backend used by `rag` |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | unset, `gemini-2.5-flash` | enables LLM explanations |

## Code map (`api/main.py`)

`latest()` / `_load()` (cached per snapshot) → `data()`; `_retriever()` / `retrieve()` (query embedding +
ChromaDB; `None` / `[]` when the rag snapshot has no collection); `post_card()` formats posts; one function per route.

## Run

```bash
docker compose up -d api                  # with chromadb, after the pipeline has run
just app                                  # api + frontend on existing data
curl localhost:8000/api/trends?limit=3
```
