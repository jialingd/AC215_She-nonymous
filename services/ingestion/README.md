# ingestion: data collector

First stage of the pipeline. Collects public AI/ML activity from every enabled source and writes it
unchanged into a new, versioned **raw snapshot**.

```
Hacker News (Algolia) ──┐
arXiv API ──────────────┤
Meta Kaggle ────────────┼──► ingestion ──► data/raw/<sid>/<source>.jsonl + manifest.json
Hugging Face Hub ───────┤                  data/raw/LATEST
Google Trends ──────────┤
sample files ───────────┘ (fallback)
```

## Sources

One module per source in `src/ingestion/sources/`, so each teammate owns one file.

| Source (`raw/<sid>/…`) | Module | Status | Needs (in `.env`, never in git) | What is collected (`configs/pipeline.yaml → ingestion.<source>`) |
|---|---|---|---|---|
| `hackernews.jsonl` | `hackernews.py` | ✅ implemented | nothing | stories + comments for 15 AI/ML queries, last 35 days |
| `arxiv.jsonl` | `arxiv.py` | 🟡 interface ready, collector TODO | nothing | new papers in `cs.LG, cs.CL, cs.CV, cs.AI, cs.RO, stat.ML` |
| `kaggle.jsonl` | `kaggle_meta.py` | 🟡 TODO | `KAGGLE_USERNAME`, `KAGGLE_KEY` | [Meta Kaggle](https://www.kaggle.com/datasets/kaggle/meta-kaggle) tables: Datasets, Competitions, Kernels, ForumTopics |
| `huggingface.jsonl` | `huggingface.py` | 🟡 TODO | `HF_TOKEN` (optional) | new models, datasets and daily papers |
| `google_trends.jsonl` | `google_trends.py` | 🟡 TODO | nothing | daily search interest per AI/ML keyword (a time series, not documents) |

A collector that is not written yet raises `NotImplementedError`: ingestion logs
`collector not implemented yet -> skipped` and carries on, so the pipeline runs today with HN only.

## Record formats (the contract with `preprocessing`)

Every record needs a unique string `id` and `"synthetic": false`. The full field lists are in each
module's docstring; summary:

| Source | Fields |
|---|---|
| hackernews | `id, kind (post/comment), title, text, author, created_utc, points, num_comments, url, permalink, story_id, query` |
| arxiv | `id (no version), title, abstract, authors[], categories[], primary_category, published, updated, url, pdf_url` |
| kaggle | `id ("<kind>:<Id>"), kind (dataset/competition/kernel/forum_topic), title, text, author, created_at, votes, comments, tags[], url` |
| huggingface | `id ("<kind>:<repo>"), kind (model/dataset/paper), title, text, author, created_at, likes, downloads, tags[], url` |
| google_trends | `id ("<keyword>\|<date>"), keyword, date (YYYY-MM-DD), interest (0-100), geo, timeframe` |

To add a source: new module with `collect(cfg) -> Iterable[dict]`, register it in
`sources/__init__.py`, add a config block, and add `normalize_<name>()` in
`services/preprocessing/src/preprocessing/sources.py`. If it needs a new library, add it to
`pyproject.toml` and run `make lock` (and remove the old `praw` / `tweepy` dependencies at the same time).

## Modes (`INGESTION_MODE` or `ingestion.mode`)

- `auto` (default): run every enabled source; fall back to the synthetic sample only if nothing was collected.
- `api`: like `auto`, but fail instead of falling back.
- `sample`: synthetic sample only (`data/sample/<source>_sample.jsonl`, made by `scripts/make_sample_data.py`).

One failing source never stops the run. Rows are deduplicated by `id` within a snapshot, and empty
output files are not written.

## Code map

| File | Role |
|---|---|
| `main.py` | `collect_real()` runs the enabled sources, `write_jsonl()` dedups and writes, `read_sample()` fallback, `main()` creates the snapshot ID, writes the manifest, updates `raw/LATEST` |
| `sources/__init__.py` | `SOURCES` registry (output name → module) |
| `sources/hackernews.py` | Algolia search with retries (implemented) |
| `sources/{arxiv,kaggle_meta,huggingface,google_trends}.py` | record contract + `collect()` stub for teammates |

## Output

- `<source>.jsonl` for each source that returned data
- `manifest.json`: parameters, per-source status (`api` / `sample` / `not_implemented` / `failed` / `empty`), row count and SHA-256 per file, image version and git commit

## Tests (`tests/`, run inside this container)

`test_registry_has_all_sources`, `test_write_jsonl_drops_duplicate_ids_and_empty_files`,
`test_unimplemented_and_failing_sources_are_skipped` (no network needed).

```bash
docker compose run --rm --no-deps ingestion uv run --no-sync --with pytest pytest -q tests
```

## Run

```bash
docker compose run --rm ingestion                     # new snapshot
INGESTION_MODE=sample docker compose run --rm ingestion
scripts/run_local.sh ingestion                        # without Docker
```

Responsible use: public data only; user names stay in the raw layer and are hashed by `preprocessing`.
