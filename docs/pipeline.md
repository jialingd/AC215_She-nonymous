# Pipeline design

```
            ┌─────────────┐   raw jsonl    ┌───────────────┐  posts.parquet  ┌─────────────┐
 Reddit ───►│             │──────────────►│               │───────────────►│             │
 X ────────►│  ingestion  │               │ preprocessing │  + warehouse    │ topic_model │
 HN ───────►│             │               │               │                 │  (BERTopic) │
 sample ───►└─────────────┘               └───────────────┘                 └──────┬──────┘
                                                                   doc_topics      │
                                              ┌────────────────────────────────────┤
                                              ▼                                    ▼
                                       ┌─────────────┐                      ┌─────────────┐
                                       │   trends    │                      │     rag     │──► ChromaDB
                                       │ (scores +   │                      │ chunk+embed │
                                       │  backtest)  │                      └──────┬──────┘
                                       └──────┬──────┘                             │
                                              └──────────────┬─────────────────────┘
                                                             ▼
                                                    ┌────────────────┐      ┌──────────┐
                                                    │  api (FastAPI) │◄────►│ frontend │ :8080
                                                    └────────────────┘      └──────────┘
```

## Stages

### 1. ingestion (`services/ingestion`)

- **Reddit:** PRAW, read-only OAuth. Collects the newest posts from 7 AI/ML subreddits, the top 5 comments per post, and keyword searches. Settings are in `configs/pipeline.yaml → ingestion.reddit`.
- **X:** API v2 `search_recent_tweets` over curated accounts and queries. Needs a paid bearer token.
- **Hacker News:** Algolia API, no key needed. Collects stories and comments matching 15 AI/ML queries from the last 35 days.
- **Modes:**
  - `auto`: use every source that is available; fall back to the synthetic sample only if nothing is collected
  - `api`: same, but fail instead of falling back
  - `sample`: synthetic sample only
- One failing source never kills the run. Rows are deduplicated by ID within a snapshot.

### 2. preprocessing (`services/preprocessing`)

1. Normalize the three sources into one schema: `post_id, platform, kind, community, author_hash, created_at, text, title, score, num_comments, url, arxiv_ids, github_urls, synthetic, snapshot_id`.
2. Validate: missing IDs, bad timestamps and future timestamps are rejected.
3. Clean text: unescape HTML, flatten markdown links, collapse whitespace.
4. Filter on length (40–4000 characters) and keep English only (langdetect).
5. Remove exact duplicates by ID and by text, then near-duplicates (Jaccard ≥ 0.92 on word 5-shingles).
6. Hash author IDs with a salted SHA-256.
7. Extract arXiv IDs and GitHub links.

Rejected rows are written with a reason (`rejected.parquet`) so you can audit them. Each snapshot is merged into `warehouse/posts.parquet`, which is the incremental, time-indexed store needed for trend detection. Newer engagement counts win.

### 3. topic_model (`services/topic_model`)

See [experiments.md](experiments.md). It fits on the whole warehouse and writes topic assignments, keywords, representative posts (closest to the topic centroid) and the embeddings.

### 4. trends (`services/trends`)

1. Builds a topic × day table: posts, engagement, unique authors, communities, and counts per platform.
2. Computes features as of a given date, ranks topics, and runs the backtest.
3. `trends.json` is what dashboard screen 1 shows.

### 5. rag (`services/rag`)

See [rag.md](rag.md).

### 6. api and frontend

See README §7. The API reads only versioned outputs, so the app always shows one consistent snapshot.

## Run instructions

| Goal | Command |
|---|---|
| Everything, one command | `make run` (or `docker compose up --build`) |
| Only the pipeline (new snapshot) | `make pipeline` |
| Only the app on existing data | `make app` |
| One stage | `docker compose run --rm topic_model` |
| One stage on a pinned data version | `SNAPSHOT_ID=<sid> docker compose run --rm trends` |
| Offline, no Docker | `make local` |
| Unit tests | `make test` |
| Save logs + outputs as evidence | `make evidence` |
