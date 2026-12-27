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
| GET | `/api/topics/{topic_id}/explain?k=5` | screen 2, *why is it rising* | papers retrieved from the knowledge base (NeurIPS / ICML / ICLR) for the topic's keywords + explanation (Gemini if `GOOGLE_CLOUD_PROJECT` (Vertex AI, ADC) or `GEMINI_API_KEY`, otherwise a template; on an LLM error the template with `llm_error`); empty evidence and a note while `data/kb/raw/` has no papers |
| GET | `/api/search?q=…&k=5` | search page | paper retrieval from ChromaDB (empty list while the knowledge base is empty) |
| GET / POST / DELETE | `/api/watchlist[/{topic_id}]` | screen 3, For you (the former researcher view) | watchlist (in memory; writes need `WATCHLIST_WRITE=true`, off on the public deployment) |
| POST | `/api/chat` | assistant (chat widget, MS4) | Server-Sent Events from a tool-using agent: `meta`, `tool`, `card`, `text`, `done` |
| GET | `/api/posts/search?q=…` | Explore a term (MS4) | weekly mention curve of any term over every warehouse post, topics, example posts |
| GET | `/api/warmup` | monitoring (MS4) | progress of the cold-start warm-up |
| GET | `/api/hot` | "Hot right now" (Emerging trends) | discussion hot list: top topics of the last 7 days on Hacker News + Hugging Face articles, from the daily list `hot/<id>/hot.json` when it is newer, else `trends/<sid>/hot.json` (a description, not a forecast) |
| GET | `/api/hot/hf-trending` | "Hot articles" (For you) | Hugging Face's own trending community articles, fetched from huggingface.co and cached for 1 h |
| POST | `/mcp` | Claude and other MCP clients | remote MCP server (Streamable HTTP, stateless, JSON): the read-only tools `get_trends`, `get_hot`, `get_topic`, `explain_topic`, `search_posts`, `search_papers`; see [docs/mcp.md](../../docs/mcp.md) |

Interactive docs: http://localhost:8000/docs (also proxied by the frontend at `:8080/docs`).
If the pipeline has not finished yet, data endpoints return `503 No '<stage>' data yet`.

### Request / response formats and examples

`API=http://localhost:8000` locally, or the Cloud Run URL printed by `just deploy-api`. All responses are JSON.
Predictions are **batch**: the nightly pipeline writes `trends.json` (LSTM P(grow) per topic) and the api serves
the latest snapshot, so a request never runs the model.

| Endpoint | Parameters | Response (main fields) |
|---|---|---|
| `GET /health` | – | `{"status": "ok", "trends_snapshot": "<sid>", "watchlist_writable": false}` (`null` snapshot before the first pipeline run) |
| `GET /api/meta` | – | per stage `{snapshot_id, created_at, metrics, code_version}` + `freshness` `{stale, snapshot_age_hours, data_until, warehouse_vs_snapshot, rows}` |
| `GET /api/trends` | `limit` 1–100 (default 10) | `{"asof", "ranked_by": "lstm", "topics": [{"rank", "topic_id", "label", "keywords", "confidence", "volume_7d", "growth_wow", "sparkline_28d", ...}]}` |
| `GET /api/topics/{id}` | path `id` (int) | `{"topic", "trend", "daily": [{"day", "posts", "hn", "arxiv", "hf", ...}], "representative_posts", "recent_posts", "related_topics"}`; `404` for an unknown id |
| `GET /api/topics/{id}/explain` | `k` papers (default 5) | `{"query", "explanation", "llm": "<model>" or null, "llm_error"?: "<type>", "evidence_type": "papers" or "topic_posts", "low_similarity"?: <best paper similarity>, "precomputed": bool, "generated_at", "evidence": [{"similarity", "text", "title", "venue", "year", "url", ...}]}` |
| `GET /api/search` | `q` (≥ 3 chars), `k` 1–20 | `{"query", "results": [same shape as evidence]}`; `422` on bad parameters |
| `GET /api/watchlist` | – | `{"topic_ids": [...]}` |
| `POST /api/watchlist/{id}` / `DELETE …/{id}` | path `id` | the updated watchlist (in memory: lost on restart, per instance on Cloud Run). **403 unless `WATCHLIST_WRITE=true`**: the public deployment is read-only, since the set is shared by every visitor; docker-compose sets it for local demos. `/health` reports `watchlist_writable` and the frontend disables the button |

```bash
API=http://localhost:8000
curl -s $API/health
curl -s "$API/api/trends?limit=3" | python3 -m json.tool | head -40
curl -s "$API/api/meta" | python3 -c "import json,sys; print(json.load(sys.stdin)['freshness'])"
curl -s $API/api/topics/41
curl -s "$API/api/topics/41/explain?k=3"
curl -s "$API/api/search?q=diffusion+language+models&k=3"
curl -s -X POST $API/api/watchlist/41 && curl -s -X DELETE $API/api/watchlist/41
```

Example (`/api/search`, shortened):

```json
{"query": "diffusion language models",
 "results": [{"similarity": 0.71, "title": "Diffusion-LM Improves Controllable Text Generation",
              "venue": "NeurIPS", "year": 2022, "url": "https://...", "text": "..."}]}
```

### MS4 endpoints: assistant, post search, warm-up

| Endpoint | Parameters | Response |
|---|---|---|
| `POST /api/chat` | JSON body `{"messages": [{"role": "user" \| "assistant", "content": "…"}], "context": {"page": "/topic/3", "topic_id": 3}}`: 1–40 messages, the last one from the user, each at most 4000 characters; `context` optional | `text/event-stream`: `meta {llm}` first; `tool {name, args}` when a tool is called; `card {type: post_trend \| topics \| topic \| papers, …}` with a tool result for the UI; `text {delta}` pieces of the answer as Gemini streams them; `done {llm, llm_error?, steps}` last. 422 on an invalid body |
| `GET /api/posts/search` | `q` 3–200 chars (required), `mode` `hybrid` (default) \| `semantic` \| `lexical`, `min_sim` 0.2–0.95 (default 0.45), `k` 1–50 example posts (default 10) | `{query, mode, min_sim, snapshot_id, semantic_available, matches {total, semantic, lexical, searched}, summary {mentions, peak_week, peak_mentions, recent_vs_prior_share, window_weeks}, partial_last_week, weekly: [{week, mentions, total, share, hn, arxiv, hf}], topics: [{topic_id, label, posts, share_of_matches}], posts: [...]}`. 422 on bad parameters, 503 before the first pipeline run |
| `GET /api/warmup` | – | warm-up progress: whether it is ready, seconds per step, files downloaded |
| `GET /api/hot` | `limit` 1–50 (default 10) | `{available, snapshot_id, asof, window_days, n_topics, topics: [{label, heat, hn_stories, hf_articles, vs_usual, stories, articles, further_reading}]}`; + `fresh: true, generated_at, trends_snapshot, fresh_snapshot` when it is the daily list (`hot/LATEST`, looked at every 5 minutes, used only if it was scored against the served trends snapshot and is not older than that snapshot's list; any problem with it falls back silently). A snapshot without `hot.json` and without a daily list answers 200 with `available: false` and no topics |
| `GET /api/hot/hf-trending` | `limit` 1–20 (default 5) | `{articles: [{title, url, author, upvotes, published_at}], fetched_at, stale}`; if huggingface.co does not answer: the last list with `stale: true`, or an empty list with `error` (never a 5xx). `HF_TRENDING_TTL` (seconds, default 3600) sets the cache time |

How they work: the assistant ([docs/assistant.md](../../docs/assistant.md)) lets Gemini call four read-only
functions of this api as tools (`get_trends`, `get_topic`, `search_posts`, `search_papers`), at most `CHAT_MAX_STEPS`
rounds, and streams the answer; without Gemini a rule-based router and templates answer instead. Post search
([docs/post_search.md](../../docs/post_search.md)) embeds only the query and compares it with the post embeddings the
topic model already wrote. The warm-up ([docs/cold_start.md](../../docs/cold_start.md)) loads the snapshot in the
background after the first request on a new instance.

```bash
curl -s "$API/api/posts/search?q=VLM&k=3" | python3 -m json.tool | head -30
curl -N -X POST $API/api/chat -H 'Content-Type: application/json' \
     -d '{"messages": [{"role": "user", "content": "What is trending this week?"}]}'
curl -s $API/api/warmup
```

### Precomputed explanations (MS5)

Between two pipeline runs a topic's explanation cannot change: the trend numbers, the retrieved papers and so the
prompt are the same. So `/explain` no longer retrieves and calls Gemini on every click:

| Source of the answer | When | `precomputed` |
|---|---|---|
| `explanations/<trends sid>/explanations.json` | the topic is one of the top `explanations.top_n` (50) and the request uses `k` = `explanations.k` (4, what the frontend sends) | `true` |
| live call, then kept in memory | any other topic or `k`; generated on the first request, reused until the trends or rag snapshot changes (per instance, lost when Cloud Run scales to zero) | `false` |

The file is written by `python -m api.precompute` (`api/precompute.py`, `just precompute-explanations`), to be run
after `trends` and `rag`: it calls the same function as a live request (`explain_live`) for each top topic, stores
only real LLM answers (a failed topic is left for the api to try live), writes a manifest with the trends and rag
snapshots as parents, and pushes the folder to the bucket. It needs the api's Gemini settings and write access to
the bucket (e.g. as `trainer-sa`; `api-sa` only reads). Without an LLM it writes nothing and exits 0.

The api reads the file of the trends snapshot it is serving (the folder name is the trends snapshot id, there is no
`LATEST`), ignores it if it was made for another rag snapshot, and looks again at most once a minute while it is
missing. `generated_at` is the time the answer was produced; the topic page shows the date for precomputed answers.

**Papers or the topic's own posts.** Retrieval always returns its `k` nearest papers, also for a topic the
knowledge base (NeurIPS / ICML / ICLR) does not cover. If the best paper is below `explanations.min_similarity`
(0.4), the papers are not used: the explanation is written from the topic's own posts instead (the most upvoted
Hacker News stories and Hugging Face articles of the last 90 days of data, then the newest papers of the topic),
the response carries `evidence_type: "topic_posts"`, those posts as `evidence`, and `low_similarity`. The topic
page then says "based on this topic's own posts". Why: in the first real run (2026-12-02, 50 topics) "wireless /
channel / csi" got papers about channels in vision models (0.24-0.28) and a fluent answer about the wrong subject,
and topics such as "trump signs / executive order" or "ai bubble" have no paper at all; on-topic papers started at
0.41 (median 0.50). HN posts are titles only, so such an answer says what is being discussed, not what the
comments say.

Not automated yet: the step is not part of the Vertex AI pipeline or the nightly workflow (see TODO.md).

## Configuration

| Env var | Default | Purpose |
|---|---|---|
| `DATA_BUCKET` | from `.env` | shared GCS bucket: the api checks each stage's `LATEST` there every minute and downloads the snapshot's files into `DATA_ROOT` |
| `GOOGLE_APPLICATION_CREDENTIALS` | `/secrets/data-service-account.json` | service-account key for the bucket |
| `DATA_ROOT` | `/app/data` | local cache of the snapshots |
| `CHROMA_HOST`, `CHROMA_PORT` | `chromadb`, `8000` | vector DB server (docker-compose). **Unset on Cloud Run**: the api then pulls the file-based index `rag/<sid>/chroma/` that the rag stage exports and opens it with `PersistentClient`; only one snapshot is kept in memory and on disk |
| `EMBEDDING_BACKEND` | `fastembed` | `tfidf` = offline fallback (must then also be what `rag` used). The rag query encoder itself is not configured here: it is the model the rag manifest names (see below) |
| `FASTEMBED_CACHE_PATH` | `/opt/models` (image) | model cache: the base MiniLM and the fine-tuned rag encoder (`/opt/models/models/embedding/<sid>/onnx`) are baked in; docker-compose points it at `./data/.model_cache`, where the fine-tuned model is pulled from the bucket instead |
| `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION` | unset, `global` | Gemini on Vertex AI through Application Default Credentials (Cloud Run: the attached service account with `roles/aiplatform.user` and `roles/serviceusage.serviceUsageConsumer` on that project; no key file). The project may differ from the one running Cloud Run (`just deploy-api` reads `GOOGLE_CLOUD_PROJECT` from `.env`, falling back to `GCP_PROJECT`). Takes precedence over the key |
| `WATCHLIST_WRITE` | unset (read-only) | `true` enables `POST` / `DELETE /api/watchlist`; keep it off on a public URL |
| `CHAT_MAX_STEPS` | 4 | maximum tool rounds per assistant question |
| `POST_SEARCH_MIN_SIM` | 0.45 | cosine threshold for a semantic match in `/api/posts/search` |
| `WARMUP` | on when `DATA_BUCKET` is set | `0` turns the cold-start warm-up off |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | unset, `gemini-3.5-flash` | Gemini Developer API with a key (local development). With neither project nor key the explanation is a template. Gemini 3.x is served at location `global` only; `gemini-2.x` names return 404 |

Any LLM failure (quota, credentials, outage) is logged as a WARNING and the endpoint returns the template answer with
`"llm": null` and `"llm_error": "<exception type>"` instead of a 500, so the page keeps working.

## Code map (`api/main.py`)

`latest()` / `_load()` (cached per snapshot) → `data()`; `_retriever()` / `query_encoder()` / `retrieve()` (query embedding +

MS4 modules: `api/chat.py` (assistant: request models, tool loop, SSE), `api/post_search.py` (post search), `api/warmup.py` (warm-up and the middleware that makes requests wait for the step they need).
ChromaDB; `None` / `[]` when the rag snapshot has no collection); `post_card()` formats posts; one function per route.

### Query encoder (MS5)

`/explain` and `/api/search` embed the query with **the model that built the rag index**, read from the rag manifest
(`params.embedding_backend` / `embedding_model`, `query_encoder()`), not from the api's config. So the encoder switches
together with `rag/LATEST`: an index built before MS5 is queried with the base MiniLM, the MS5 index
(`researchpulse_papers_ft-<sid>`) with the fine-tuned export `models/embedding/<sid>/onnx`. That model is baked into
the image (`scripts/stage_models.py` stages it from the bucket before `just push-images` builds; the build checks it is
there), so a cold start does not download it; without the baked copy it is pulled from the bucket. Its `model.onnx`
must have the sha256 rag recorded (`embedding_model_sha256`), otherwise retrieval answers 503 rather than returning
neighbours from another vector space. Post search (`api/post_search.py`) keeps the topic model's base encoder.

Deploying a new encoder: export it (`just export-embedding-onnx <sid>`), set `rag.embedding_model`, then
`just push-images` and `just deploy-api` **before** the rag run that builds the new index: the new api serves the old
index with the old model until `rag/LATEST` moves, then switches by itself within a minute. (An api revision from
before MS5 builds its encoder from its own config and must not see an index made with another model.)

## Run

```bash
docker compose up -d api                  # with chromadb, after the pipeline has run
just app                                  # api + frontend on existing data
curl localhost:8000/api/trends?limit=3
```

## Cloud Run (MS3)

The same image runs as a serverless service; nothing in the code is Cloud-Run-specific, only the environment
differs (see the table above and `scripts/deploy_api.sh`):

| | docker-compose / VM | Cloud Run |
|---|---|---|
| vectors | Chroma server (`CHROMA_HOST=chromadb`) | file-based index `rag/<sid>/chroma/` from the bucket (`CHROMA_HOST` unset) |
| credentials | key file in `./secrets`, path in `.env` | attached service account `api-sa` (ADC), no key |
| LLM | `GEMINI_API_KEY` (optional) | Gemini on Vertex AI via `GOOGLE_CLOUD_PROJECT` |
| port | 8000 (`PORT` default) | 8080 (`PORT` set by Cloud Run) |
| new data | `docker compose restart api` or the 60 s LATEST check | the 60 s LATEST check only; one snapshot kept in memory |

```bash
just push-images            # images to Artifact Registry (GCP_PROJECT / GCP_REGION / GAR_REPO in .env)
just deploy-api             # gcloud run deploy ... (prints the URL); just deploy-api <tag> for a specific image
curl -s https://<service-url>/health
```

Prerequisites (once, by whoever owns the GCP project): a runtime service account that can read the bucket and call
Vertex AI (`roles/storage.objectViewer` + `roles/aiplatform.user` + `roles/serviceusage.serviceUsageConsumer`; the
MS3 service runs as the team's data service account, the GKE deployment as `researchpulse-api-gke`); the deploying account needs `roles/iam.serviceAccountUser`
on it to attach it. Memory: the api holds the whole warehouse, the Chroma
index and the two MiniLM models (base for post search, fine-tuned for rag), and on Cloud Run the filesystem counts as memory, so `API_MEMORY=4Gi` is the default;
check `docker stats` locally after `/api/trends`, `/api/topics/<id>` and `/explain` before lowering it.
Logs: Cloud Run → Logs, or `gcloud run services logs read researchpulse-api --region <region>`.
