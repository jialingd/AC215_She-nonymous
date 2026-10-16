# Pipeline design

```mermaid
flowchart LR
    subgraph DAILY["Daily trend pipeline"]
        direction LR
        SRC["HN · arXiv · Meta Kaggle<br/>Hugging Face · Google Trends<br/>(or synthetic sample)"] --> ING["ingestion<br/>raw/{sid}/*.jsonl"]
        ING --> PRE["preprocessing<br/>posts.parquet + warehouse<br/>google_trends.parquet"]
        PRE --> TM["topic_model<br/>BERTopic"]
        TM --> TR["trends<br/>scores + backtest"]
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

Every stage writes `data/<stage>/<sid>/` with a `manifest.json` (see [data_versioning.md](data_versioning.md)).
Pipeline containers are one-shot jobs ordered with `depends_on: service_completed_successfully`.

## Stages

### 1. ingestion (`services/ingestion`)

One collector module per source in `src/ingestion/sources/`; each yields records in a fixed format
(documented in the module and in [services/ingestion/README.md](../services/ingestion/README.md)).

| Source | Status | What |
|---|---|---|
| Hacker News | ✅ implemented | AI/ML stories of the **past 3 years up to 30 days ago** (any link: papers, blogs, news, GitHub), kept if they link to an AI venue / lab or any *.ai site, an AI/ML arXiv paper, contain an AI/ML keyword or are semantically close to AI/ML; **day-relative popularity tiers** (top 5 % and 75–95th percentile all kept, lower 75 % sampled at 20 % with weight 5); popularity = points, comment count, percentile (no comment texts); fetched nightly and incrementally (`just schedule`) |
| arXiv | interface ready, collector by a teammate | new papers in cs.LG / cs.CL / cs.CV / cs.AI / cs.RO / stat.ML |
| Meta Kaggle | interface ready, collector by a teammate | Datasets, Competitions, Kernels, ForumTopics tables (Kaggle API key) |
| Hugging Face | interface ready, collector by a teammate | new models, datasets, daily papers |
| Google Trends | interface ready, collector by a teammate | daily search interest per keyword (time series) |

- **Modes** (`INGESTION_MODE` or `ingestion.mode`):
  - `auto`: run every enabled source; fall back to the synthetic sample only if nothing is collected
  - `api`: same, but fail instead of falling back
  - `sample`: synthetic sample only
- A collector that is not written yet is skipped with a log line; one failing source never kills the run.
  Rows are deduplicated by ID within a snapshot.

### 2. preprocessing (`services/preprocessing`)

1. Normalize every source into one schema: `post_id, platform, kind, community, author_hash, created_at,
   text, title, score, num_comments, url, arxiv_ids, github_urls, synthetic, snapshot_id`
   (`platform` ∈ `hn, arxiv, kaggle, hf`; normalizers in `sources.py`).
2. Validate: missing IDs, bad timestamps and future timestamps are rejected.
3. Clean text: unescape HTML, flatten markdown links, collapse whitespace.
4. Filter on length (40–4000 characters) and keep English only (langdetect).
5. Remove exact duplicates by ID and by text, then near-duplicates (Jaccard ≥ 0.92 on word 5-shingles).
6. Hash author IDs with a salted SHA-256.
7. Extract arXiv IDs and GitHub links.
8. Google Trends rows go to their own table, `processed/<sid>/google_trends.parquet` (keyword × day).

Rejected rows are written with their reason to `rejected.parquet`. Clean posts are appended to the
cumulative `warehouse/posts.parquet` (dedup on `post_id`; synthetic rows never mix with real data).

### 3. topic_model (`services/topic_model`)

Embeds all warehouse documents (MiniLM via fastembed), clusters them with BERTopic (UMAP + HDBSCAN),
and writes topic assignments, c-TF-IDF keywords, representative documents (closest to the topic
centroid) and the embeddings. With `TOPIC_EXPERIMENTS=1` a small grid against KMeans is logged.

### 4. trends (`services/trends`)

1. Builds a topic × day table: posts, engagement, unique authors, communities, and counts per platform
   (`hn, arxiv, kaggle, hf`), so a topic rising on several sources is flagged as cross-platform.
2. Computes features as of a given date, ranks topics, and runs the backtest.
3. `trends.json` is what dashboard screen 1 shows. Google Trends interest is the next feature to add.

### 5. rag (`services/rag`)

Builds the paper knowledge base: conference paper files from `data/kb/raw/` plus arXiv papers from the
warehouse → normalize, dedup → chunk → embed → ChromaDB. Reuses the collection when nothing changed.
See [rag.md](rag.md).

### 6. api and frontend

See README §7. The API reads only versioned outputs, so the app always shows one consistent snapshot.
*Why is it rising* retrieves papers for the topic's keywords from the knowledge base.

## Run instructions

| Goal | Command |
|---|---|
| Everything, one command | `just run` (or `docker compose up --build`) |
| Only the pipeline (new snapshot) | `just pipeline` |
| Only the app on existing data | `just app` |
| One stage | `docker compose run --rm topic_model` |
| One stage on a pinned data version | `SNAPSHOT_ID=<sid> docker compose run --rm trends` |
| Rebuild the knowledge base after uploading papers | `just gcs-pull && docker compose run --rm rag` |
| Offline, no Docker | `just local` |
| Unit tests (inside the containers) | `just test` (or `just test-local` without Docker) |
