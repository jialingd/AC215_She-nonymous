# scripts/huggingface/ — standalone Hugging Face collector and history backfill

> **Status (MS2):** the pipeline's Hugging Face collector now lives in
> [`src/data-collector/ingestion/sources/huggingface.py`](../../src/data-collector/ingestion/sources/huggingface.py)
> and is normalized by `normalize_huggingface()` in
> [`src/data-processor/preprocessing/sources.py`](../../src/data-processor/preprocessing/sources.py); change those
> files, not this folder. What is still used from here is **`backfill.py`**: it produced the 2023-09-01 → 2026-09-20
> Daily Papers history that `just import-huggingface` imports (`ingestion/import_huggingface_history.py`).
> The rest of this folder is the earlier exploration step, kept for reference.

This was first written as a standalone collector for the two Hugging Face sources picked in the data-sources
review for this project: the **Daily Papers** feed and **new / trending Models,
Datasets, Spaces**. It follows the same engineering pattern as the `ingestion` container
(versioned snapshots + manifest via the shared `rp_common` library), and was used outside
the Docker pipeline as a staging area to inspect real output before the collector moved into
`src/data-collector`.

## Layout

    client.py       HTTP GET with retries/backoff + optional HF_TOKEN auth header
    papers.py       Daily Papers feed + keyword paper search
    artifacts.py    Models / Datasets / Spaces search + HF's own /api/trending
    normalize.py    preview-only mapping onto the pipeline's shared post schema
    collect.py      CLI entrypoint: runs every collector, writes versioned snapshots
    config.yaml     what to search for / which tags to track (mirrors configs/pipeline.yaml)
    tests/test_offline_smoke.py   fixture-based test, no network needed
    eda/eda.py      exploratory analysis of a snapshot -> eda/figures/<snapshot_id>/
    backfill.py     multi-year Daily Papers backfill, one file per day, resumable
    data/           generated output (gitignored except data/README.md)

## Run it

    cd scripts/huggingface
    pip install pyyaml            # the only new dependency; everything else is stdlib (urllib)
    python3 collect.py                      # one collection run
    python3 collect.py --normalize-preview  # also preview the pipeline-schema mapping

Optional: set `HF_TOKEN` (or `HUGGINGFACE_TOKEN`) in your environment to raise your
rate limit — no key is required to run this at all.

**Verify it works before relying on it:** `python3 tests/test_offline_smoke.py` runs the
whole collect -> write -> normalize path against canned fixture data (no network) and
passed when this was built. It proves the plumbing is sound; it does NOT prove the
field names assumed in `papers.py` / `artifacts.py` match a live response — see the
caveat below.

## Backfill (Daily Papers history)

    python3 backfill.py                                  # last 3 years, up to yesterday (UTC)
    python3 backfill.py --start 2023-10-16 --end 2026-10-15
    python3 backfill.py --status                         # coverage report, no requests

- Writes `data/backfill/daily_papers/day=YYYY-MM-DD.jsonl`, one file per day. An empty
  file means the feed had no papers that day (weekends); `--status` lists empty
  *weekdays*, which are worth checking.
- **Resumable:** a day is written atomically only after all its pages succeed, and days
  that already have a file are skipped. After a crash, Ctrl-C or failed days
  (`_failures.json`, exit code 1), re-run the same command. `--overwrite` re-fetches.
- Each run writes an rp_common manifest to `_runs/<run_id>.json` (params, files with
  sha256 + row counts, coverage).
- Upvotes/comments are as of collection time; every row has `collected_at`.

## What it collects

| Source | Endpoint(s) | Why |
|---|---|---|
| Daily Papers | `GET /api/daily_papers`, `GET /api/papers/search` | curated AI/ML papers with real engagement (upvotes/comments); gives you the arXiv id and often a GitHub/project link for free |
| Models / Datasets / Spaces | `GET /api/models`, `/api/datasets`, `/api/spaces`, `GET /api/trending` | the "people are building it" signal — new or trending artifacts by search term / Hub tag, independent of social-media discussion |

## Output layout

    data/raw/<snapshot_id>/
      daily_papers.jsonl
      models.jsonl
      datasets.jsonl
      spaces.jsonl
      manifest.json        <- same shape as the ingestion container's manifests (sha256, row
                               counts, params, code_version) -- written with the real
                               rp_common library, not a reimplementation
    data/raw/LATEST         <- snapshot_id of the most recent run

Each `.jsonl` row keeps the source's native fields rather than being forced into the
pipeline's shared schema at collection time — the same split the main pipeline uses
between `ingestion` (raw-ish) and `preprocessing` (normalized). `normalize.py` maps
those raw rows onto the shared schema
(`post_id, platform, kind, community, author_hash, created_at, text, title, score,
num_comments, url, arxiv_ids, github_urls, synthetic, snapshot_id`) as a **preview
only** (`--normalize-preview`), for whoever wires this into `src/data-processor`.
`author_hash` is intentionally left `null` here: the real salted SHA-256 hashing
happens in the preprocessing stage, not here.

## Field names and time windows

Field names were checked against a real run on 2026-10-16 (725 papers, 1,052 models,
937 datasets, 1,021 spaces). Every row also keeps the untouched API item under `raw`.

- **Papers:** count by `submitted_at` (day the paper hit the HF feed), not
  `published_at` (arXiv date, often weeks earlier). Keyword-search results
  (`search_query` set) span all years -- exclude them from daily counts.
  `ai_keywords` (HF-generated, ~99% coverage) is a free concept list per paper.
- **Models / datasets / spaces:** each search/tag query is paged newest-first until
  items fall outside `window_days`. Busy tags like `text-generation` can produce more
  than `max_pages_per_query` pages per window; when that happens the run logs a warning
  and lists the query under `metrics.truncated_queries` in `manifest.json`, and that
  count is a lower bound. Model rows have no description text on the list endpoint.
- **Overlap between queries:** an item returned by several searches/tags is stored once,
  with every query that found it in `matched_queries` -- count per query from that list.
- **Text coverage:** models have no description on the list endpoint; spaces found by
  search come back with only id/sdk/tags (only trending spaces carry titles and
  descriptions); datasets mostly have a description.
- **Trending:** `/api/trending` caps `limit` at 20 and is a ranking, not a time series.

## What moved into the pipeline

- Collection: `src/data-collector/ingestion/sources/huggingface.py` (Daily Papers enabled for MS2; models /
  datasets implemented but switched off, `kinds: [paper]` in `configs/pipeline.yaml`).
- Normalization and the incremental merge into `data/warehouse/posts.parquet`: `src/data-processor`.
- History: `backfill.py` here → `just import-huggingface`.
