# ingestion: data collector

First stage of the pipeline. Collects public AI/ML activity from every enabled source and writes it
unchanged into a new, versioned **raw snapshot**.

```
Hacker News (Algolia) ──┐
arXiv API ──────────────┤
Hugging Face Hub ───────┤
Hugging Face blog ──────┴──► ingestion ──► data/raw/<sid>/<source>.jsonl + manifest.json
                                           data/raw/LATEST
```

## Sources

One module per source in `ingestion/sources/`, so each teammate owns one file.

| Source (`raw/<sid>/…`) | Module | Status | Needs (in `.env`, never in git) | What is collected (`configs/pipeline.yaml → ingestion.<source>`) |
|---|---|---|---|---|
| `hackernews.jsonl` | `hackernews.py` | ✅ implemented | nothing | AI/ML **stories** (no comment texts) from **2023-09-01 (`start_date`) up to 7 days ago**, any link type, kept by the AI/ML filter, with day-relative popularity tiers; fetched nightly and incrementally; points / comments of each day fetched once more when it turns 30 days old (`hackernews_engagement.jsonl`). Details below. |
| `arxiv.jsonl` | `arxiv.py` | ✅ implemented | nothing | every **cs.AI or cs.LG** paper (cross-lists count) by the UTC day of its first version; history imported once from a CSV (`just import-arxiv`), then the same 7-day lag as HN. Details below. |
| `huggingface.jsonl` | `huggingface.py` | ✅ implemented | `HF_TOKEN` (optional) | Daily Papers feed (+ keyword search): history imported once (`just import-huggingface`), then the same 7-day-lag, state-tracked nightly catch-up as arXiv / HN. New models/datasets from the last `window_days` days exist but are off in MS2 (`kinds: [paper]`). Spaces are not collected. Details below. |
| `hf_articles.jsonl` | `hf_articles.py` | ✅ implemented | `HF_TOKEN` (optional) | Hugging Face blog posts and community articles: **title, body text, author, upvotes, tags**, from 2023-09-01 up to 7 days ago, same state-tracked window as the others. No history import: the first run pages through the whole history (~280 list requests + one page per article). Details below. |

A collector that is not written yet raises `NotImplementedError`: ingestion logs
`collector not implemented yet -> skipped` and carries on. All sources (Hacker News, arXiv, Hugging Face Daily Papers, Hugging Face articles) are implemented now; only Google Trends was dropped (see decisions in researchpulse-context.md).

## Record formats (the contract with `preprocessing`)

Every record needs a unique string `id`. The full field lists are in each module's docstring; summary:

| Source | Fields |
|---|---|
| hackernews | `id, kind (post), title, text, author, created_utc, points, num_comments, points_pct, pop_tier, sample_weight, day_rank, hn_type, url, domain, link_type, link_domains, arxiv_ids, ai_check, ai_score, permalink, story_id, collected_day` |
| arxiv | `id (no version), title, abstract, authors[], categories[], primary_category, published, updated, url, pdf_url` |
| huggingface | `id ("<kind>:<repo>"), kind (model/dataset/paper), title, text, author, created_at, likes, downloads, tags[], url` |
| hf_articles | `id ("article:<path after /blog/>"), kind (article), section (main/community), title, text (article body), author, author_type (user/org), author_plan (enterprise/team/plus/none), author_followers, canonical, created_at, likes, likes_7d, tags[], categories[], url` |

To add a source: new module with `collect(cfg) -> Iterable[dict]`, register it in
`sources/__init__.py`, add a config block, and add `normalize_<name>()` in
`src/data-processor/preprocessing/sources.py`. If it needs a new library, add it to
`pyproject.toml` and run `just lock`.

## Hacker News collection logic

1. **Which days.** A lagged window: stories created between the fixed `start_date` (2023-09-01, the same first day as arXiv and Hugging Face) and 7 days ago (`window_end_days_ago: 7`). Collected days are stored in `data/state/hackernews_days.json`: the first run backfills from `start_date` (queried in 7-day blocks, `chunk_days`), each nightly run only fetches the day that has just turned 7 days old, and any day missing since `start_date` is caught up automatically.
   **Two passes (MS5; until MS4 one pass at 30 days).** Which stories exist, and so every count (volume, authors, share, per-source counts), is final on the posting day; only points and comment counts keep growing. So a day is collected at T-7 and its engagement is fetched once more at T-30 (`engagement_refresh_days_ago: 30`): days collected while younger than 30 days are listed as `refresh_pending` in `data/state/hackernews_state.json` (the same file as the done days, written atomically and uploaded as one object, so a day can never be done without its refresh entry; `hackernews_days.json` stays as a legacy mirror of the done days for older images); once a pending day is 30 days old, its stories are queried again and their current points / comments are written to `raw/<sid>/hackernews_engagement.jsonl` (`id, points, num_comments, collected_day, refreshed_on`). Preprocessing applies them only to stories already in the warehouse, so the refresh never adds or drops a story and the counts do not move after T-7; tiers and `day_rank` stay as computed at T-7. `trends` reads engagement only once it is final (the last 23 days are masked). A block whose request fails (or whose response has no `hits`) stays undone / pending, the other blocks are kept, and the source is reported as `partial` / `failed` in the raw manifest; a pending day still not refreshed `refresh_overdue_days` (2) after it was due is logged as `HN engagement refresh overdue` (the 23-day mask assumes the refresh happened on time). The lag 7 / 14 / 30 comparison is in [docs/experiments.md](../../docs/experiments.md#experiment-5-ms5-count-lag-7--14--30-days). (Before MS3 the window was a rolling `window_start_days_ago: 1095`; its start moved forward every day, so 2023-09-01 … 2023-10-16 was never collected. The first run with `start_date` backfills that gap, ~1,700 stories, without touching the days already done.) Weekends are collected like weekdays. `just reset-data` clears the state so the next `just pipeline` re-collects everything with new rules.
2. **Popularity tiers, relative to the same day.** HN points are extremely skewed (one sample day: median 3 points, 90th percentile ~35, 95th ~100, 99th ~350; the few-hundred-point stories on the front page are the top ~3 %). So there is no fixed points cut-off. Among the day's stories with ≥ 2 points (1 point = only the submitter's vote), `points_pct` is the percentile of a story's points; stories at or above the 95th percentile are **high**, 75th to 95th **mid**, the rest **low**. High and mid stories are all kept; low ones are sampled at 20 % (deterministic hash of the id) with `sample_weight = 5`, so weighted counts still estimate the real volume and the first low-traction posts of a new topic are not lost.
3. **Signals.** Stories only; comment texts are not collected. Popularity = `points`, `num_comments`, `points_pct`, `day_rank` (rank by points among that day's kept AI/ML stories). HN's historical front-page position is not available from any public API.
4. **Any link.** Papers, blogs, news, GitHub, social posts or Ask/Show HN text are all allowed; `link_type` records which (research / github / ai_org / social / web / text).
5. **AI/ML filter** (`ai_check`, first rule that applies wins):
   - `domain`: links to an AI research venue (Hugging Face, OpenReview, NeurIPS / ICML / ICLR / PMLR, ACL Anthology, CVF, AAAI, IJCAI, JMLR, Distill), an AI lab (openai.com, anthropic.com, deepmind, ...) or **any `*.ai` site** (`ai_tlds`: meta.ai, liquid.ai, krea.ai, ...).
   - `arxiv_category`: links to an arXiv paper whose category tag is AI/ML (`arxiv_categories`).
   - `keyword`: the title or link URL contains an AI/ML term as a whole word (~180 built-in terms incl. *image model*, *coding agent*, *vibe coding*, model and lab names). Ambiguous names only count as phrases ("Gemini protocol", "to grok" are not AI).
   - `semantic`: no keyword, but the title is close to AI/ML descriptions in MiniLM space (cosine ≥ 0.45; ≥ 0.35 for links to general research sites such as IEEE, ACM, Nature, Science, which publish a lot of AI but not only AI). Stored as `ai_score`.
   - Everything else is dropped.
6. **Tags.** HN has no topic tags, only item types. Only `story` is queried (no job ads / polls); Ask HN / Show HN are kept (`hn_type`).
7. **Checking the filter.** `just eval-hn-sample` / `just eval-hn-score` (`scripts/eval_hn_filter.py`): hand-label a sample of kept *and* rejected stories, get precision / recall and the best thresholds (Experiment 3 in `docs/experiments.md`).

## arXiv collection logic

1. **Scope.** Every paper whose categories include `cs.AI` or `cs.LG` (`categories`; cross-lists count), by the
   UTC day of its **first** version (arXiv `submittedDate`). Metadata only (title, abstract, authors, categories).
   Same rules as the history script, so history and nightly data match.
2. **History, imported once (no API calls).** `scripts/arxiv/download_arxiv_history.py` produced
   `arxiv_ai_lg_2023-09-01_2026-09-01_with_citations.csv` (213,374 papers + Semantic Scholar counts, which the
   import drops). Put it in `data/external/arxiv/history_v1/` or the
   bucket and run `just import-arxiv`: `ingestion/import_arxiv_history.py` validates the whole file, writes it as
   one raw snapshot (`raw/<sid>/arxiv.jsonl`, manifest with the CSV's SHA-256), marks every day
   2023-09-01 … 2026-09-01 done in `data/state/arxiv_days.json`, and preprocessing then adds it to the warehouse.
   It refuses to run twice (`--force` to re-import).
3. **Nightly.** Collects the days from `start_date` up to `window_end_days_ago` (7) days ago that are not done
   yet: normally the one day that has just turned 7 days old, the same lag as Hacker News, so both sources end
   on the same day. arXiv has no engagement, so there is no second pass. The first run after the import catches up the gap since 2026-09-01 (`max_days_per_run`
   caps it). With an empty state (history not imported) it logs a warning and collects nothing, so a nightly
   run never starts a multi-hour backfill.
4. **API use.** One query per day, paged by 100, at least 5 s between requests (arXiv asks for ≥ 3 s), retries
   with backoff on HTTP 429 / 5xx. A day is marked done only when all pages arrived and the counts agree; a
   failing day stops the run and is retried the next night.
5. **Not collected:** citation counts. They are always "as of today", so they would leak the future into the
   backtest; the history's Semantic Scholar counts are archived separately for after-the-fact evaluation.

## Hugging Face collection logic

1. **Daily Papers.** One request per day to `/api/daily_papers` (a clean daily time series), paged with
   `p=0,1,...` until a short page. Same incremental, state-tracked catch-up as arXiv / HN: the history from
   `daily_papers.start_date` (2023-09-01) to the lag boundary is imported once with `just import-huggingface`
   (`ingestion/import_huggingface_history.py`, reading the `scripts/huggingface/backfill.py` output), which marks
   those days done in `state/huggingface_days.json`. Each nightly run then collects the days from `start_date` up
   to `window_end_days_ago` (7) days ago that are not done yet, normally the one day that has just turned 7 days
   old (capped at `max_days_per_run`); HF upvotes are not a model input, so there is no second pass; a day that fails is not marked done and is retried next run. With an empty
   state (history not imported) a warning is logged and nothing is collected. `created_at` = the day the paper hit
   the HF feed (`submittedOnDailyAt`), not its arXiv date. Optional keyword search (`search_queries`,
   `/api/papers/search`) picks up long-tail papers the daily feed misses; it has no date range, so the same lag is
   applied by filtering `created_at`, and it is re-queried every run (duplicates are dropped by `id`).
2. **Artifacts (off in MS2: `kinds: [paper]`).** New models and datasets created in the last `artifacts.window_days`
   days, paged newest-first per search term (`search_queries`) and per Hub tag (`tags`) until an item falls outside
   the window; a query that hits `max_pages_per_query` first is logged and its count is then a lower bound. They are
   disabled for MS2 because they can only be paged newest-first (many pages to reach a lagged day) and the EDA
   found them noisy. Spaces are intentionally not collected (noisy, little text, see `researchpulse-context.md`).
3. **Client.** Stdlib `urllib` only (no new dependency): retries with backoff on 429 / 5xx, `Link` header
   pagination, optional `HF_TOKEN` for a higher rate limit. Records from both collectors share one `id`
   namespace (`"<kind>:<repo or arXiv id>"`) so they dedupe correctly within one `huggingface.jsonl`.

4. **Attention signal, not topic volume.** Imported Daily Papers are arXiv papers already in the warehouse, so
   `trend-scoring` counts HF rows only in the `hf` / `hf_upvotes` columns (not in volume, growth label, authors or
   communities) and `model-training`'s topic model leaves them out of its fit; they still get a topic via `transform()`.

## Hugging Face articles collection logic

Source: <https://huggingface.co/blog>, through its two JSON list endpoints (public, not documented; checked
2026-11-30). Dry run of the whole history on 2026-11-30 with the settings below: **2,926 articles** (main 587,
community 2,339).

1. **Two sections.** `main` = `/api/blog` (Hugging Face's own posts plus articles of Team / Enterprise
   organisations such as allenai, ibm-granite, nvidia; 14 per page). `community` = `/api/blog/community?sort=recent`
   (articles any user can publish; 20 per page). Both are newest first and have no date parameter.
2. **Which days.** The days from `start_date` (2023-09-01) to 7 days ago (`window_end_days_ago`) that are not in
   `data/state/hf_articles_days.json`. A run pages from the newest post down to the oldest day it needs and marks
   the days done only when every page was read; a failed run marks nothing and is repeated. The first run is the
   backfill (~280 list requests, about 3 minutes, plus the article pages, see 7), a nightly run reads 1 page of
   `main` and about 10 of `community`.
3. **Filters.**
   - `exclude_tags: [partnerships]`: vendor announcements. Only Hugging Face's own posts carry tags, so articles of
     other organisations cannot be filtered this way.
   - `community.min_upvotes: 2`: of ~4,200 community articles about 1,900 have 0 or 1 upvote (ads, SEO pages).
   - No limit per author (`community.max_per_author_per_day: 0`): limiting one author's posts is done in
     `trend-scoring`, per (author, day, topic), once these rows are counted there (see TODO.md). Organisations
     with a paid Hugging Face plan are exempt from it; for that the record keeps `author_plan`.
     Dry run 2026-12-02: 23 author-days with more than 2 community posts; 8 are paid organisations (exempt), 15
     are users or free organisations, among them the two hackathon organisations (up to 10 posts in a day).
   - Non-English posts are removed later by `preprocessing` (`english_only`), like for every source.
4. **Upvotes.** `likes` is the count at collection time, `likes_7d` the upvotes of the last 7 days. With the 7-day
   lag `likes_7d` of a nightly-collected post is its first week and comparable between posts; for the backfilled
   history `likes` is the total up to the backfill day (0 to 3 years after posting), not an as-of value.
5. **Categories.** `tags` are the post's own tags, `categories` the ones that are a category of the site's filter
   bar (CV, NLP, ethics, ...). 452 of the 587 `main` posts have tags and 320 a category; community articles have none.
6. **Not in the model yet.** `preprocessing` writes these rows with `platform = hf_article` and a community that
   says who published it: `hf/blog` (main section), `hf/org` (community section, organisation with a paid plan:
   enterprise / team / plus) or `hf/community` (community section, everyone else). They get a topic and show up in post search and as representative posts, but `trend-scoring`
   counts only `hn` + `arxiv` as volume and `hf` as attention, so the ranking and the LSTM do not change. Using
   them as a discussion signal (second ranking) is the next step.
7. **Article body** (`fetch_body: true`). The list endpoints return titles only and there is no JSON endpoint for
   one article, so the body is read from the article's HTML page: the text of the paragraphs, headings, list items
   and quotes inside the `blog-content` block (no code blocks, no navigation). The whole text is stored in `raw/`
   (`body_max_chars: 0`); `preprocessing` cuts it to its `max_chars` (4000), as for every source. One
   request per kept article: ~2,900 for the history (about half an hour), a handful per night. A page that cannot
   be read gives an empty `text` and the article is kept with its title; 10 failures in a row stop the run before
   any day is marked done. The text used downstream is title + body + tags + url.

## Fresh feed for "Hot right now" (`ingestion/fresh.py`)

Everything above is collected 7 days after it was written, because the forecast needs counts that no longer
change. The "Hot right now" list needs the opposite, so at the end of every run ingestion also writes a small
second feed, which never reaches `raw/` or the warehouse:

- **Hacker News**: the stories of the last 8 days (`ingestion.fresh.days`: the list's 7-day window + today), fetched
  now with the points they have now, through the collector's own code (`hackernews.recent_records`: same AI/ML
  filter, same day-relative tiers) but without its state, so a day is fetched again every night until it leaves
  the window.
- **Hugging Face articles**: the newest pages of the blog and community lists (title, author, upvotes; no article
  pages).
- Output: `fresh/<id>/posts.jsonl` (warehouse column names, no body text), `embeddings.npy` (the topic model's
  encoder, one row per post), `manifest.json`, `fresh/LATEST`. `trends/hot_fresh.py` turns it into
  `hot/<id>/hot.json` ([trend-scoring README](../trend-scoring/README.md#the-hot-list-once-a-day)).
- A failure here only logs a WARNING: the raw snapshot of the run is already written and pushed. If Hacker News
  fails no feed is written (the site keeps yesterday's list); if Hugging Face fails the feed has no articles.
- Alone: `docker compose run --rm --no-deps ingestion python -m ingestion.fresh`, or both steps: `just hot-fresh`.
  Switch off: `ingestion.fresh.enabled: false` in `configs/pipeline.yaml`.

## Modes (`INGESTION_MODE` or `ingestion.mode`)

- `auto` (default): run every enabled source; a source that is not implemented yet or fails is logged and skipped.
- `api`: like `auto`, but stop with an error as soon as a source fails.

One failing source never stops an `auto` run, and rows written before a failure are kept. Rows are
deduplicated by `id` within a snapshot, and empty output files are not written. Only real API data is
collected; there is no offline sample.

## Code map

| File | Role |
|---|---|
| `ingestion/main.py` | `collect_real()` runs the enabled sources, `write_jsonl()` dedups and writes, `main()` creates the snapshot ID, writes the manifest, updates `raw/LATEST`, then calls `fresh.run()` |
| `ingestion/fresh.py` | the fresh feed of the hot list: last 8 days of HN stories + HF articles with today's numbers, embedded → `fresh/<id>/` |
| `ingestion/sources/__init__.py` | `SOURCES` registry (output name → module) |
| `ingestion/sources/hackernews.py` | Algolia search with retries, lagged window, tiers, AI/ML filter (implemented) |
| `ingestion/sources/arxiv.py` | arXiv API client with rate limit + retries, day-by-day lagged window, consistency checks (implemented) |
| `ingestion/import_arxiv_history.py` | one-off import of the history CSV as a raw snapshot + state (`just import-arxiv`) |
| `ingestion/sources/huggingface.py` | stdlib HTTP client + Daily Papers / artifacts collectors (implemented) |
| `ingestion/sources/hf_articles.py` | blog + community article lists and article pages: paging, lagged window, filters, body text (implemented; reuses the HTTP client of `huggingface.py`) |

## Output

- `<source>.jsonl` for each source that returned data
- `manifest.json`: parameters, per-source status (`api` / `not_implemented` / `failed` / `partial` / `empty`), row count and SHA-256 per file, image version and git commit

## Tests (`tests/`, run inside this container)

`test_ingestion.py`: `test_registry_has_all_sources`, `test_write_jsonl_drops_duplicate_ids_and_empty_files`,
`test_unimplemented_and_failing_sources_are_skipped`, `test_rows_written_before_a_failure_are_kept`.
`test_hackernews.py`: the pure helpers of the HN collector (lagged window, day blocks, hosts and link types,
keyword matching, the AI/ML rules, day-relative tiers and deterministic sampling).
`test_arxiv.py`: lagged window, feed parsing and checks, paging, the nightly run (needs the imported history,
marks only complete days, retries a failed day), and the history import (snapshot, manifest, state, validation
before writing, no second import). No network needed: the API client is faked.
`test_fresh.py`: the fresh feed (which days, record shape of both sources, HN failure writes nothing, HF failure
keeps the HN posts, files and manifest, switched off by config). No network, the encoder is a stand-in.
`test_hf_articles.py`: record shape, lagged window and day state, paging stop, incremental runs, the filters
(partnerships, minimum upvotes, one post in both sections), the optional per-author day limit (off by default), the body text
(extraction from a page, one failed page, an outage), a failed run marks nothing,
a wrong page index is an error.

```bash
docker compose run --rm --no-deps ingestion uv run --no-sync --with pytest pytest -q tests
```

## Run

```bash
docker compose run --rm ingestion          # new snapshot
scripts/run_local.sh ingestion             # without Docker
```

Responsible use: public data only; user names stay in the raw layer and are hashed by `preprocessing`.
