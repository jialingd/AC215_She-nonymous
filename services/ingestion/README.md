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
| `hackernews.jsonl` | `hackernews.py` | ✅ implemented | nothing | AI/ML stories that **link to research** (arXiv, Hugging Face, OpenReview, NeurIPS / ICML / ICLR; arXiv-linked stories need an AI/ML arXiv category or an AI/ML title) + their comments, **from the past 3 years up to 30 days ago** so points and comments have settled; fetched nightly and incrementally (`just schedule`) |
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
| hackernews | `id, kind (post/comment), title, text, author, created_utc, points, num_comments, url, permalink, story_id, link_domains, arxiv_ids, ai_check, day_rank, hn_type, collected_day` |
| arxiv | `id (no version), title, abstract, authors[], categories[], primary_category, published, updated, url, pdf_url` |
| kaggle | `id ("<kind>:<Id>"), kind (dataset/competition/kernel/forum_topic), title, text, author, created_at, votes, comments, tags[], url` |
| huggingface | `id ("<kind>:<repo>"), kind (model/dataset/paper), title, text, author, created_at, likes, downloads, tags[], url` |
| google_trends | `id ("<keyword>\|<date>"), keyword, date (YYYY-MM-DD), interest (0-100), geo, timeframe` |

To add a source: new module with `collect(cfg) -> Iterable[dict]`, register it in
`sources/__init__.py`, add a config block, and add `normalize_<name>()` in
`services/preprocessing/src/preprocessing/sources.py`. If it needs a new library, add it to
`pyproject.toml` (the old `praw` / `tweepy` dependencies are already removed) and run `just lock`.

## Hacker News collection logic

1. **Which days.** A lagged window: items created between 3 years ago and 30 days ago (`window_start_days_ago: 1095`, `window_end_days_ago: 30`). Posts younger than 30 days are skipped because their points and comment counts are still growing. Collected days are stored in `data/state/hackernews_days.json`: the first run backfills the 3 years (queried in 7-day blocks, `chunk_days`), and each nightly run only fetches the day that has just turned 30 days old. HN is active every day, so weekends are collected like weekdays (they are just quieter). `HN_FORCE_REFETCH=1` re-fetches the whole window.
2. **Link filter (required).** Algolia is searched for every domain in `link_domains`, and a story is kept only if its URL (or a link in the text of an Ask/Show HN post) really points to arXiv, Hugging Face, OpenReview or the NeurIPS / ICML / ICLR sites. Stories under `min_points` (default 2; 1 point is only the submitter's own vote) are skipped.
3. **AI/ML filter (no per-query keyword list).** A linked story is kept if any of these holds: it links to Hugging Face / OpenReview / a conference site (`ai_check: domain`); a linked arXiv paper has an AI/ML category tag from `arxiv_categories` (`arxiv_category`); or its title mentions AI/ML, matched as whole words from `title_terms` such as AI, ML, LLM, GPT, neural, diffusion (`title_keyword`). Other arXiv stories (physics, math, ...) are dropped. If the arXiv API is down, stories without an AI title are kept as `unverified`.
4. **Signals.** `points`, `num_comments`, the comments themselves (one `/items/<id>` request per story, up to `max_comments_per_story`), `day_rank` (rank by points among that day's collected stories) and `hn_type` (story / ask_hn / show_hn). HN's historical front-page position is not available from any public API, so `day_rank` is the rank signal. Downstream, `trends` turns points + comments into engagement features (`log_engagement`, `engagement_growth`).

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
