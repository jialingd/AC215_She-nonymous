# Pipeline design

```mermaid
flowchart LR
    subgraph DAILY["Daily trend pipeline"]
        direction LR
        SRC["Hacker News · arXiv<br/>Hugging Face"] --> ING["ingestion<br/>raw/{sid}/*.jsonl"]
        ING --> PRE["preprocessing<br/>posts.parquet + warehouse"]
        PRE --> TM["topic_model<br/>BERTopic"]
        TM --> TR["trends<br/>LSTM ranking + backtest"]
    end
    subgraph KB["Knowledge base"]
        direction LR
        FILES[("paper files<br/>NeurIPS · ICML · ICLR<br/>data/kb/raw")] --> RAG["rag<br/>normalize · chunk · embed"]
    end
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
| Hacker News | ✅ implemented | **stories only** (no comment texts) from **2023-09-01 (`start_date`) up to 7 days ago** (points / comments fetched again at 30 days), kept if they pass the AI/ML filter (link to an AI venue / lab or any `*.ai` site, link to an AI/ML arXiv paper, AI/ML keyword in title or URL, or semantically close to AI/ML); **day-relative popularity tiers** (top 5 % and 75–95th percentile all kept, lower 75 % sampled at 20 % with weight 5); fetched nightly and incrementally (`just deploy-nightly`) |
| arXiv | ✅ implemented | every cs.AI or cs.LG paper by the day of its first version; history 2023-09-01 → 2026-09-01 imported once from a CSV (`just import-arxiv`), then nightly the day that has just turned 7 days old (`data/state/arxiv_days.json`) |
| Hugging Face | ✅ implemented for MS2: Daily Papers only (`kinds: [paper]`); history 2023-09-01 → the lag boundary imported once from the backfill (`just import-huggingface`), then nightly the day that has just turned 7 days old (`data/state/huggingface_days.json`). Models / datasets are implemented but off until MS3 | one request per day to `/api/daily_papers` (+ a few keyword searches). An **attention signal, not topic volume**: the papers are already arXiv papers, so `trends` counts them only in the `hf` / `hf_upvotes` columns and `topic_model` leaves them out of its fit |

- **Modes** (`INGESTION_MODE` or `ingestion.mode`):
  - `auto`: run every enabled source; a collector that is not written yet, or that fails, is logged and skipped
  - `api`: same, but stop with an error on the first failing source
- Rows are deduplicated by ID within a snapshot. The days already collected are stored per source in
  `data/state/{hackernews,arxiv,huggingface,hf_articles}_days.json`, so a nightly run only fetches the day that has just turned 7 days old (MS5; 30 days until MS4), plus the HN engagement refresh of the day that has just turned 30 days old.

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

### 5. rag (`src/rag-indexer`)

Builds the paper knowledge base: NeurIPS / ICML / ICLR paper files from `data/kb/raw/` (arXiv is a trend
signal only and is not indexed) → normalize, dedup → chunk → embed → ChromaDB. Reuses the collection when nothing changed.
With no papers at all it logs a warning and exits successfully without an index. See [rag.md](rag.md).

### 6. api and frontend

See README §7. The API reads only versioned outputs, so the app always shows one consistent snapshot.
*Why is it rising* retrieves papers for the topic's keywords from the knowledge base.

## Run instructions

| Goal | Command |
|---|---|
| Everything, one command | `just run` (or `docker compose up --build`) |
| Only the pipeline (new snapshot) | `just pipeline` |
| Every night on GCP (MS3): collect + merge into the warehouse | `just deploy-nightly` once (Cloud Scheduler → Workflows → Cloud Run Jobs ingestion → preprocessing); test with `just nightly-run` |
| Train on GCP (on demand) | `just pipeline-vertex` (Vertex AI: preprocessing → topic_model → trends on `raw/LATEST`) |
| Every night on the VM (legacy MS2; do not combine with the above) | `just schedule` (cron → `just pipeline`) |
| Only the app on existing data | `just app` |
| One stage | `docker compose run --rm topic_model` |
| One stage on a pinned data version | `docker compose run --rm -e SNAPSHOT_ID=<sid> trends` |
| Rebuild the knowledge base after adding papers | `git pull && docker compose up -d chromadb && docker compose run --rm --no-deps rag` |
| Without Docker | `just local` (real APIs, TF-IDF embeddings) |
| Unit tests (inside the containers) | `just test` (or `just test-local` without Docker) |
