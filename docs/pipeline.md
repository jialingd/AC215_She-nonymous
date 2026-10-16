# Pipeline design

```mermaid
flowchart LR
    subgraph DAILY["Daily trend pipeline"]
        direction LR
        SRC["Hacker News · arXiv<br/>Hugging Face · Google Trends"] --> ING["ingestion<br/>raw/{sid}/*.jsonl"]
        ING --> PRE["preprocessing<br/>posts.parquet + warehouse<br/>google_trends.parquet"]
        PRE --> TM["topic_model<br/>BERTopic"]
        TM --> TR["trends<br/>LSTM ranking + backtest"]
    end
    subgraph KB["Knowledge base"]
        direction LR
        FILES[("paper files<br/>NeurIPS · ICML · ICLR<br/>data/kb/raw")] --> RAG["rag<br/>normalize · chunk · embed"]
    end
    PRE -->|arXiv papers| RAG
    RAG --> CH[("ChromaDB")]
    TR --> API["api (FastAPI) :8000"]
    CH --> API
    API --> FE["frontend :8080"]
```

Every stage writes `<stage>/<sid>/` with a `manifest.json` (see [data_versioning.md](data_versioning.md)).
Pipeline containers are one-shot jobs ordered with `depends_on: service_completed_successfully`.
**Hand-off between containers = one shared GCS bucket** (`DATA_BUCKET`): each stage pulls its inputs from the
bucket into its local working copy, runs, and pushes its outputs back; the api reads the newest snapshot from
the bucket. Without `DATA_BUCKET` the stages use the local `./data` folder only.
All data is real API data; there is no synthetic or offline sample.

## Stages

### 1. ingestion (`src/data-collector`)

One collector module per source in `ingestion/sources/`; each yields records in a fixed format
(documented in the module and in [src/data-collector/README.md](../src/data-collector/README.md)).

| Source | Status | What |
|---|---|---|
| Hacker News | ✅ implemented | **stories only** (no comment texts) from the **past 3 years up to 30 days ago**, kept if they pass the AI/ML filter (link to an AI venue / lab or any `*.ai` site, link to an AI/ML arXiv paper, AI/ML keyword in title or URL, or semantically close to AI/ML); **day-relative popularity tiers** (top 5 % and 75–95th percentile all kept, lower 75 % sampled at 20 % with weight 5); fetched nightly and incrementally (`just schedule`) |
| arXiv | collector in progress (teammate) | new papers in cs.LG / cs.CL / cs.CV / cs.AI / cs.RO / stat.ML |
| Hugging Face | collector in progress (teammate) | new models, datasets, daily papers |
| Google Trends | collector in progress (teammate) | daily search interest per keyword (time series) |

- **Modes** (`INGESTION_MODE` or `ingestion.mode`):
  - `auto`: run every enabled source; a collector that is not written yet, or that fails, is logged and skipped
  - `api`: same, but stop with an error on the first failing source
- Rows are deduplicated by ID within a snapshot. The HN days already collected are stored in
  `data/state/hackernews_days.json`, so a nightly run only fetches the day that has just turned 30 days old.

### 2. preprocessing (`src/data-processor`)

1. Normalize every source into one schema: `post_id, platform, kind, community, author_hash, created_at,
   text, title, score, num_comments, day_rank, points_pct, sample_weight, url, arxiv_ids, github_urls, snapshot_id`
   (`platform` ∈ `hn, arxiv, hf`; normalizers in `sources.py`).
2. Validate: missing IDs, bad timestamps and future timestamps are rejected.
3. Clean text: unescape HTML, flatten markdown links, collapse whitespace.
4. Filter on length (40–4000 characters) and keep English only (langdetect).
5. Remove exact duplicates by ID and by text, then near-duplicates (Jaccard ≥ 0.92 on word 5-shingles).
6. Hash author IDs with a salted SHA-256.
7. Extract arXiv IDs and GitHub links.
8. Google Trends rows go to their own table, `processed/<sid>/google_trends.parquet` (keyword × day).

Rejected rows are written with their reason to `rejected.parquet`. Clean posts are appended to the
cumulative `warehouse/posts.parquet` (dedup on `post_id`, newest engagement numbers win).

### 3. topic_model (`src/model-training`)

Embeds all warehouse documents (MiniLM via fastembed), clusters them with BERTopic (UMAP + HDBSCAN),
and writes topic assignments, c-TF-IDF keywords, representative documents (closest to the topic
centroid) and the embeddings. With `TOPIC_EXPERIMENTS=1` a small grid against KMeans is logged.

### 4. trends (`src/trend-scoring`)

1. Builds a topic × day table (sample-weighted): posts, engagement, unique authors, communities, and counts
   per source (`hn, arxiv, hf`).
2. **Primary model: a global LSTM** shared by all topics. It reads the last 28 days of each topic and predicts
   P(next-7-day volume ≥ 1.3 × last-7-day volume). `trends.json` (dashboard screen 1) is ranked by it; if it
   cannot be trained yet (too little history), the ranking falls back to the rule score (`ranked_by` says which).
3. Backtest: the LSTM is compared with popularity, engagement, week-over-week growth, moving-average z-score,
   a rule score and a logistic regression on the same time-ordered split, with precision@5.
4. Google Trends interest is the next feature to add, once its collector writes data.

### 5. rag (`src/rag-indexer`)

Builds the paper knowledge base: conference paper files from `data/kb/raw/` plus arXiv papers from the
warehouse → normalize, dedup → chunk → embed → ChromaDB. Reuses the collection when nothing changed.
With no papers at all it logs a warning and exits successfully without an index. See [rag.md](rag.md).

### 6. api and frontend

See README §7. The API reads only versioned outputs, so the app always shows one consistent snapshot.
*Why is it rising* retrieves papers for the topic's keywords from the knowledge base.

## Run instructions

| Goal | Command |
|---|---|
| Everything, one command | `just run` (or `docker compose up --build`) |
| Only the pipeline (new snapshot) | `just pipeline` |
| Every night on the VM | `just schedule` (cron → `just pipeline`) |
| Only the app on existing data | `just app` |
| One stage | `docker compose run --rm topic_model` |
| One stage on a pinned data version | `docker compose run --rm -e SNAPSHOT_ID=<sid> trends` |
| Rebuild the knowledge base after adding papers | `git pull && docker compose up -d chromadb && docker compose run --rm --no-deps rag` |
| Without Docker | `just local` (real APIs, TF-IDF embeddings) |
| Unit tests (inside the containers) | `just test` (or `just test-local` without Docker) |
