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
| hackernews | `id, kind (post), title, text, author, created_utc, points, num_comments, points_pct, pop_tier, sample_weight, day_rank, hn_type, url, domain, link_type, link_domains, arxiv_ids, ai_check, ai_score, permalink, collected_day` (stories only) |
| arxiv | `id (no version), title, abstract, authors[], categories[], primary_category, published, updated, url, pdf_url` |
| kaggle | `id ("<kind>:<Id>"), kind (dataset/competition/kernel/forum_topic), title, text, author, created_at, votes, comments, tags[], url` |
| huggingface | `id ("<kind>:<repo>"), kind (model/dataset/paper), title, text, author, created_at, likes, downloads, tags[], url` |
| google_trends | `id ("<keyword>\|<date>"), keyword, date (YYYY-MM-DD), interest (0-100), geo, timeframe` |

To add a source: new module with `collect(cfg) -> Iterable[dict]`, register it in
`sources/__init__.py`, add a config block, and add `normalize_<name>()` in
`services/preprocessing/src/preprocessing/sources.py`. If it needs a new library, add it to
`pyproject.toml` (the old `praw` / `tweepy` dependencies are already removed) and run `just lock`.

## Hacker News collection logic

1. **Which days.** A lagged window: stories created between 3 years ago and 30 days ago (`window_start_days_ago: 1095`, `window_end_days_ago: 30`). Posts younger than 30 days are skipped because their points and comment counts are still growing. Collected days are stored in `data/state/hackernews_days.json`: the first run backfills the 3 years, each nightly run only fetches the day that has just turned 30 days old. Weekends are collected like weekdays. `just reset-data` clears the state so the next `just pipeline` re-collects everything with new rules.
2. **Popularity tiers, relative to the same day.** HN points are extremely skewed (one sample day: median 3 points, 90th percentile ~35, 95th ~100, 99th ~350; the few-hundred-point stories on the front page are the top ~3 %). So there is no fixed points cut-off. Among the day's stories with ≥ 2 points (1 point = only the submitter's vote), `points_pct` is the percentile of a story's points; stories at or above the 95th percentile are **high**, 75th to 95th **mid**, the rest **low**. High and mid stories are all kept; low ones are sampled at 20 % (deterministic hash of the id) with `sample_weight = 5`, so weighted counts still estimate the real volume and the first low-traction posts of a new topic are not lost.
3. **Signals.** Stories only; comment texts are not collected. Popularity = `points`, `num_comments`, `points_pct`, `day_rank`. HN's historical front-page position is not available from any public API.
4. **Any link.** Papers, blogs, news, GitHub, social posts or Ask/Show HN text are all allowed; `link_type` records which (research / github / ai_org / social / web / text).
5. **AI/ML filter** (`ai_check`, first rule that applies wins):
   - `domain`: links to an AI research venue (Hugging Face, OpenReview, NeurIPS / ICML / ICLR / PMLR, ACL Anthology, CVF, AAAI, IJCAI, JMLR, Distill), an AI lab (openai.com, anthropic.com, deepmind, ...) or **any `*.ai` site** (`ai_tlds`: meta.ai, liquid.ai, krea.ai, ...).
   - `arxiv_category`: links to an arXiv paper whose category tag is AI/ML (`arxiv_categories`).
   - `keyword`: the title or link URL contains an AI/ML term as a whole word (~180 built-in terms incl. *image model*, *coding agent*, *vibe coding*, model and lab names). Ambiguous names only count as phrases ("Gemini protocol", "to grok" are not AI).
   - `semantic`: no keyword, but the title is close to AI/ML descriptions in MiniLM space (cosine ≥ 0.45; ≥ 0.35 for links to general research sites such as IEEE, ACM, Nature, Science, which publish a lot of AI but not only AI). Stored as `ai_score`.
   - Everything else is dropped.
6. **Tags.** HN has no topic tags, only item types. Only `story` is queried (no job ads / polls); Ask HN / Show HN are kept (`hn_type`).
7. **Checking the filter.** `just eval-hn-sample` / `just eval-hn-score` (`scripts/eval_hn_filter.py`): hand-label a sample of kept *and* rejected stories, get precision / recall and the best thresholds (Experiment 3 in `docs/experiments.md`).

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
