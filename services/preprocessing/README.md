# preprocessing: data processor

Turns a raw snapshot into one clean, unified, deduplicated posts table, and appends it to the
cumulative **warehouse** that the models read.

```
data/raw/<sid>/*.jsonl ──► preprocessing ──► data/processed/<sid>/posts.parquet
                                         ├─► data/processed/<sid>/rejected.parquet       (row + reason)
                                         ├─► data/processed/<sid>/google_trends.parquet  (keyword × day)
                                         └─► data/warehouse/posts.parquet                (all snapshots)
```

## Steps

1. **Normalize** every source into one schema: `post_id, platform, kind, community, author_hash,
   created_at, text, title, score, num_comments, url, arxiv_ids, github_urls, synthetic, snapshot_id`.

   | Source | `platform` | `community` | `text` | `score` / `num_comments` |
   |---|---|---|---|---|
   | Hacker News | `hn` | `hackernews` | story title + text + URL, or comment body | points / comments |
   | arXiv | `arxiv` | primary category (e.g. `cs.CL`) | title + abstract | 0 / 0 |
   | Meta Kaggle | `kaggle` | `kaggle/<kind>` | title + description | votes / comments |
   | Hugging Face | `hf` | `hf/<kind>` | title + description + tags | likes / 0 |

   **Google Trends** is a keyword × day time series, so it is written separately to
   `processed/<sid>/google_trends.parquet` (`keyword, date, interest, geo, timeframe`) and does not go
   through the steps below.
2. **Validate**: reject missing IDs, unparsable or future timestamps.
3. **Clean text**: unescape HTML, strip tags, flatten markdown links, collapse whitespace.
4. **Filter**: 40–4000 characters, English only (`langdetect`).
5. **Deduplicate**: by ID, by exact text, then near-duplicates (Jaccard ≥ 0.92 on word 5-shingles).
6. **Anonymize**: author names → salted SHA-256 (`AUTHOR_HASH_SALT`), first 16 hex characters.
7. **Extract** arXiv IDs and GitHub links.
8. **Merge** into the warehouse (dedup on `post_id`, keep the newest engagement numbers). Synthetic
   rows are never mixed into a warehouse that holds real data.

Every rejected row is kept in `rejected.parquet` with its reason, and the reason counts go into the manifest.
The thresholds are motivated in [`notebooks/eda.ipynb`](../../notebooks/eda.ipynb) (Section 3).

## Settings (`configs/pipeline.yaml → preprocessing`)

| Key | Default | Meaning |
|---|---|---|
| `min_chars` / `max_chars` | 40 / 4000 | length filter |
| `english_only` | true | drop posts that langdetect does not label `en` |
| `near_duplicate_threshold` | 0.92 | Jaccard on word 5-shingles |
| `author_hash_salt_env` | `AUTHOR_HASH_SALT` | env var that holds the salt |

## Code map (`src/preprocessing/main.py`)

`normalize_hn` (main.py), `normalize_arxiv / normalize_kaggle / normalize_huggingface / normalize_google_trends`
(sources.py, one per source, matching the ingestion record contracts) → `validate` → `clean_text`, `_strip_html` →
`is_english` → `shingles`, `near_duplicates` → `hash_author` → `main()` (merge + manifest).

## Tests (`tests/`, run inside this container)

| Test | Checks |
|---|---|
| `test_clean_text_strips_markdown_and_whitespace` | markdown links flattened, whitespace collapsed |
| `test_author_hash_is_stable_and_anonymous` | same input → same 16-character hash; the name is not recoverable; `[deleted]` → `None` |
| `test_near_duplicates_detected` | near-identical posts flagged by 5-shingle Jaccard |
| `test_normalize_hn` | Hacker News records map to the unified schema; HTML stripped |
| `test_sources.py` (4 tests) | arXiv / Kaggle / Hugging Face records map to the schema; empty sources; Google Trends dedup and 0-100 clipping |

```bash
make test                                   # all containers
docker compose run --rm --no-deps preprocessing uv run --no-sync --with pytest pytest -q tests
```

## Run

```bash
docker compose run --rm preprocessing
SNAPSHOT_ID=<sid> docker compose run --rm preprocessing   # re-process an exact raw snapshot
```
