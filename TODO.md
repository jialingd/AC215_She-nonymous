# TODO

Open work after the first full run on the complete history (2026-10-18). Items marked **(team)** change what
a "trend" means or how the shared data store is operated: discuss them before implementing.
Background and reasoning for each item: [docs/experiments.md](docs/experiments.md).

## Where we are (2026-10-18)

- Warehouse: 263,428 posts up to 2026-09-18 (HN 45,657 from 2023-10-17; arXiv 217,771 from 2023-09-01),
  both sources on the same 30-day lag.
- Full pipeline ran end to end (snapshot `20261018T195109Z-3cdfed`) with the fast topic model on branch
  `topic-model-fast`: embed the first 300 characters, embeddings cached by `post_id`, BERTopic fitted on a 50k
  sample and every post assigned with `transform()`. Embedding 263k posts took 73 min once; later runs only
  embed new posts. 412 topics.
- Backtest (test 2025-07-04 to 2026-09-11, 19 % positives) precision@5: **LSTM 0.70**, logreg 0.59,
  engagement 0.23, popularity 0.15, rule score 0.09, week-over-week growth 0.09, MA z-score 0.04.

## MS2 (due 2026-10-20)

- [ ] Screenshots: `docker compose ps -a` on the VM, the app (dashboard, topic detail, *why is it rising*), Swagger, Artifact Registry and the bucket in the Cloud Console → `docs/evidence/screenshots/`
- [ ] Commit `docs/evidence/20261018T195109Z-3cdfed/` (`just evidence`; install `uv` on the VM first so the processed-posts sample is written too)
- [ ] Fill the result tables in `docs/experiments.md` (datasets, topic model, backtest) and state the limits below
- [ ] `just push-images` (Artifact Registry)
- [ ] Review and merge `topic-model-fast` into `milestone2-template`
- [ ] Hugging Face collector into `src/data-collector/ingestion/sources/huggingface.py` (Bernice)

## Evaluation (MS3)

- [ ] **Time-ordered train / validation / test split** instead of the single 60/40 split; fit the topic model on the train period only and assign later posts with `transform()`; embargo between periods = prediction horizon. Tune `min_topic_size`, LSTM `lookback` / `hidden` / `epochs` on validation only (all are untuned today; the LSTM loss was still falling after 20 epochs).
- [ ] **Walk-forward backtest** (time-series k-fold): refit every 3 months, test on the next 3 months (~11 folds, 2024-01 to 2026-09), report mean ± spread of precision@5. Sliding 6-month fit window. Removes the look-ahead leakage of the current topic fit.
- [ ] **Prediction horizon as a parameter**: compare 7 / 14 / 30 days; split `short_window` (features) from a new `horizon_days` (label).
- [ ] **Citation counts as long-term validation** (never as features): do topics flagged early get more-cited papers later? Compare within the same publication month. Counts are archived in `data/external/arxiv/history_v1/…_with_citations.csv` (retrieved 2026-10).
- [ ] Check what the LSTM ranks: are its top-5 just large topics? (the label needs ≥ 5 posts next week, which favours large topics; growth-based baselines score below the 19 % base rate, i.e. recent growth tends to revert)

## What a "trend" is (team)

- [ ] arXiv dominates the total volume used for the label, so the model mostly predicts paper growth and HN attention is diluted. Options: separate labels per source / HN growth as the main target; shares instead of counts (removes overall growth and the weekly / deadline cycles of arXiv); rank topics where papers **and** discussion grow together higher.
- [ ] Let arXiv define the topics (fit on papers) and assign HN / HF with `transform()` as attention signals: trend = discussion growing relative to paper output.

## Topic model and compute

- [ ] **Freeze the topic model**: refit monthly / quarterly, assign new posts nightly with `transform()` → stable topic ids, no look-ahead, nightly run in minutes.
- [ ] Heavy stages weekly (topic_model, trends, rag), collection nightly (ingestion, preprocessing).
- [ ] Sample by month (equal posts per month) instead of uniformly, so recent high-volume months do not dominate topic discovery.
- [ ] If small emerging topics are missed (a topic needs ~80+ posts to appear in a 50k sample): larger `fit_sample` or smaller `min_topic_size`.
- [ ] Inspect the topics: e.g. the largest one, "cognitive overload / ai age / highlevel machine", looks like generic AI-opinion posts.
- [ ] Strip URLs from HN text before the c-TF-IDF keywords (labels like "llm inference / accelerators httpswwwdatabrickscom…").
- [ ] `rag` syncs `data/kb/raw/README.md` with the bucket and overwrote the git version on the VM: skip README files in the kb sync.

## Data

- [ ] HN starts 2023-10-17, arXiv 2023-09-01: give the HN collector a fixed `start_date: 2023-09-01` (or set `window_start_days_ago: 1143` once) to backfill the 47 days.
- [ ] HF Daily Papers upvotes: history collected 0–3 years after posting, nightly after 30 days → check whether upvotes depend on paper age before using them; otherwise use only "featured on day X". HF models / datasets: count new artifacts (`createdAt`), not likes / downloads.

## Operations (team)

- [ ] Only **one** machine may run the nightly cron against the shared bucket. Decide which; disable or retarget the GitHub Actions workflow "daily HN ingestion" on `main`.
- [ ] `just schedule` on that machine after the team decision.
- [ ] `just gcs-push` fails with the data service account (no bucket-metadata permission): use `gcloud storage cp`, or fix `scripts/sync_gcs.sh`.
