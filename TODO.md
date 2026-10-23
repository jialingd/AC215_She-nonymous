# TODO

Open work after the MS2 submission run (2026-10-20), updated after the MS2 code review (2026-10-23). Items marked **(team)** change what
a "trend" means or how the shared data store is operated: discuss them before implementing.
Background and reasoning for each item: [docs/experiments.md](docs/experiments.md).

## Where we are (2026-10-20, MS2 run `20261020T064206Z-05709d`)

- Warehouse: 281,206 posts up to 2026-09-20, all sources on the same 30-day lag: arXiv 218,079 (from 2023-09-01),
  HN 45,790 (from 2023-10-17), Hugging Face Daily Papers 17,337 (attention signal only: not volume, not in the
  label, left out of the topic fit; the only model input is the LSTM's `log1p(hf)` feature).
- Fast topic model: first 300 characters embedded, embeddings cached by `post_id` (the run embedded 153 new
  posts in 23 s), BERTopic fitted on 50,000 of the 263,869 HN + arXiv posts, every post assigned with
  `transform()`. 419 topics.
- Backtest (test 2025-07-05 to 2026-09-13, 1,088 as-of dates, base rate 0.195) precision@5: **LSTM 0.676**,
  logreg 0.582, engagement 0.232, popularity 0.150, rule score 0.078, week-over-week growth 0.078, MA z-score 0.051.
  Four LSTM runs on the same volume sources (2026-10-18 to 10-20): 0.676-0.704, so 0.704 -> 0.676 is run-to-run
  noise, not Hugging Face.
- Result figures for the slides: `docs/evidence/figures/` (experiment log table, logreg coefficients, LSTM loss).

## MS2 (due 2026-10-20)

- [x] Screenshots (re-taken 2026-10-20, committed): `docker compose ps -a` on the VM, the app (dashboard, topic detail, *why is it rising*), Swagger, Artifact Registry and the bucket in the Cloud Console → `docs/evidence/screenshots/`
- [x] Evidence committed: `docs/evidence/20261018T195109Z-3cdfed/` and `docs/evidence/20261020T064206Z-05709d/` (MS2 run)
- [x] Result tables in `docs/experiments.md` (datasets, topic model, backtest, limits)
- [x] `just push-images` (Artifact Registry): pushed to Bernice's project `researchpulse-511821` on 2026-10-20 (no push permission in the shared project `unique-voice-511517-b8`); [ ] push again to the shared project once an owner grants Artifact Registry Writer
- [x] Review and merge `topic-model-fast` into `milestone2-template` (already an ancestor of `milestone2-template`)
- [x] Hugging Face collector in `src/data-collector/ingestion/sources/huggingface.py` (Yi Yuan / Bernice, merged into `topic-model-fast`); open issues below under **Hugging Face (team)**
- [x] ~~`configs/pipeline.yaml` has the `arxiv:` key twice~~: deleted the first, empty block (Bernice, 2026-10-19)
- [x] Fix links to the removed `data/kb/raw/README.md` (now `data/README.md`) in `README.md` and `docs/setup_vm.md`
- [x] Result figures `docs/evidence/figures/` and comments for the TF review (Dockerfiles, compose, credentials, versioning, models, tests; comments only, no code change), 2026-10-23

## Cloud training and deployment (MS3, from L13 / L14)

Today everything runs as `docker compose` on one VM (`researchpulse-vm`, CPU only) and results are logged only to jsonl.

**Training on Vertex AI + W&B (L13)** → `src/ml-workflow/`
- [ ] Submit `model-training` and `trend-scoring` as Vertex AI custom jobs, reusing their Artifact Registry images; inputs and outputs stay in `DATA_BUCKET` (`rp_common/remote.py` already pulls and pushes). CPU is enough for the JAX LSTM; request a GPU (check quota) only if the topic-model embeddings are the bottleneck (263k posts took 73 min on the VM).
- [ ] Log to W&B: LSTM loss per epoch, precision@5 of the LSTM and every baseline, the `configs/pipeline.yaml` parameters, and the snapshot ID as the run name. Log each `TOPIC_EXPERIMENTS` grid variant as its own run. Keep the jsonl logs as a fallback when `WANDB_API_KEY` is not set.
- [ ] Tune the LSTM (lookback, hidden size, learning rate, epochs) as a W&B sweep on the validation split (see Evaluation).
- [ ] Save the LSTM weights to `trends/<sid>/` (today only predictions and the backtest are written).
- [ ] Credentials: the job runs as a service account (bucket access + Vertex AI User); `WANDB_API_KEY` comes from Secret Manager or the job's env, never from git.

**Serving on Cloud Run (L14)** → `src/deployment/`, `src/model-deploy/`
- [ ] Deploy `api-service` and `frontend-app` as Cloud Run services (public URL instead of `localhost:8080`); the frontend proxies `/api` to the api service URL.
- [ ] **(team)** ChromaDB needs persistent storage, which Cloud Run does not have: keep it on the VM, give it a persistent service, or rebuild the index from `rag/<sid>/` in the bucket at startup.
- [ ] Runtime service account for the api: read the bucket and call Gemini through Vertex AI (replaces `GEMINI_API_KEY`); no JSON key, ADC / impersonation for local development; settings through env vars (`DATA_BUCKET`, `GEMINI_MODEL`, region).
- [ ] Nightly pipeline as Cloud Run Jobs (same images, batch command, results to the bucket) triggered by Cloud Scheduler, replacing the VM cron (see Operations: only one machine may run it).
- [ ] Prerequisite: images in the shared project's Artifact Registry (blocked, see MS2).

## Evaluation (MS3)

- [ ] **Time-ordered train / validation / test split** instead of the single 60/40 split; fit the topic model on the train period only and assign later posts with `transform()`; embargo between periods = prediction horizon. Tune `min_topic_size`, LSTM `lookback` / `hidden` / `epochs` on validation only (all are untuned today; the LSTM loss was still falling after 20 epochs).
- [ ] **Walk-forward backtest** (time-series k-fold): refit every 3 months, test on the next 3 months (~11 folds, 2024-01 to 2026-09), report mean ± spread of precision@5. Sliding 6-month fit window. Removes the look-ahead leakage of the current topic fit.
- [ ] **Prediction horizon as a parameter**: compare 7 / 14 / 30 days; split `short_window` (features) from a new `horizon_days` (label).
- [ ] **Citation counts as long-term validation** (never as features): do topics flagged early get more-cited papers later? Compare within the same publication month. Counts are archived in `data/external/arxiv/history_v1/…_with_citations.csv` (retrieved 2026-10).
- [ ] Check what the LSTM ranks: are its top-5 just large topics? (the label needs ≥ 5 posts next week, which favours large topics; growth-based baselines score below the 19 % base rate, i.e. recent growth tends to revert). On 2026-10-20, 6 of the top 10 are HN topics (arXiv share ≤ 6 %); the top 9 have 5-31 posts in the last 7 days and mostly negative week-over-week growth.
- [ ] **Embargo the logreg baseline too**: only the LSTM's training dates stop 7 days before the test period; logreg trains on every date before the split, so its last 7 training labels look into the test period (docs/experiments.md says "same training dates").
- [ ] Report run-to-run spread (several seeds / reruns) next to every precision@5; four reruns already differ by 0.03.
- [ ] Ablation: LSTM with and without the `hf` input, to show whether Hugging Face helps at all.

## What a "trend" is (team)

- [ ] arXiv is 83 % of the volume, but topics are mostly single-source (361 of 419 topics are > 80 % arXiv), so HN topics are not diluted; the problem is that one global LSTM is trained mostly on paper topics (weekly / deadline cycles) and one ranking mixes two kinds of growth, paper output and discussion, at very different volumes (on 2026-10-20, 6 of the top 10 are small HN topics). The `share` feature is also scaled by total, mostly arXiv, volume. Options: separate labels per source / HN growth as the main target; shares instead of counts (removes overall growth and the weekly / deadline cycles of arXiv); rank topics where papers **and** discussion grow together higher.
- [ ] Let arXiv define the topics (fit on papers) and assign HN / HF with `transform()` as attention signals: trend = discussion growing relative to paper output.
- [ ] Topics are mostly single-source (2026-10-20: 361 of 419 topics are > 80 % arXiv, 47 are < 20 % arXiv): HN titles and arXiv abstracts embed far apart, so "papers and discussion grow together" is rarely visible. Options: link HN stories to the papers they cite, embed per source, or the arXiv-defined topics above.

## Topic model and compute

- [ ] **Freeze the topic model**: refit monthly / quarterly, assign new posts nightly with `transform()` → stable topic ids, no look-ahead, nightly run in minutes.
- [ ] Heavy stages weekly (topic_model, trends, rag), collection nightly (ingestion, preprocessing).
- [ ] Sample by month (equal posts per month) instead of uniformly, so recent high-volume months do not dominate topic discovery.
- [ ] If small emerging topics are missed (a topic needs ~80+ posts to appear in a 50k sample): larger `fit_sample` or smaller `min_topic_size`.
- [ ] Inspect the topics: e.g. the largest one, "cognitive overload / ai age / highlevel machine", looks like generic AI-opinion posts.
- [ ] Strip URLs from HN text before the c-TF-IDF keywords (labels like "llm inference / accelerators httpswwwdatabrickscom…").
- [x] ~~`rag` synced `data/kb/raw/README.md` with the bucket~~: resolved, that README was merged into `data/README.md` (Esther).

## Data

- [ ] HN starts 2023-10-17, arXiv 2023-09-01: give the HN collector a fixed `start_date: 2023-09-01` (or set `window_start_days_ago: 1143` once) to backfill the 47 days.
- [ ] HF Daily Papers upvotes: history collected 0–3 years after posting, nightly after 30 days → check whether upvotes depend on paper age before using them; otherwise use only "featured on day X". HF models / datasets: count new artifacts (`createdAt`), not likes / downloads.

## Hugging Face (team)

Found when merging the HF collector (2026-10-18). Not changed yet; agree with Bernice first.

- [x] ~~**No 30-day lag.**~~ Daily Papers now use `window_end_days_ago` (30, same as HN/arXiv): the 14-day window ends 30 days ago, not today; `search_queries` results are filtered the same way (the search endpoint has no date param). (Bernice, 2026-10-19)
- [x] ~~**Models / datasets** can only be paged newest-first~~: `kinds: [paper]` for MS2 (Bernice, 2026-10-19). Re-enable for MS3 once they count new artifacts instead of cumulative likes/downloads.
- [x] ~~**No history in the pipeline.**~~ Imported (17,337 papers, 2023-09-01 → 2026-09-20, `state/huggingface_days.json`). Original note: **No history in the pipeline.** Only the last 14 days are collected each run, so the HF series (and the LSTM's `hf` feature) is ~0 before today. Import Bernice's Daily Papers backfill (2023-09-01 → 2026-10-15, 18,346 papers) like `just import-arxiv`, with a `state/huggingface_days.json`.
- [x] ~~**Double counting with arXiv.**~~ For MS2: drop the `hf:paper:` row when its arXiv id is already present as an `arxiv:` row in the same snapshot (`preprocessing/main.py`, reason `duplicate_hf_arxiv_paper`); keeps the canonical arXiv text, no tag noise. (Bernice, 2026-10-19). Only dedups within one snapshot's batch, not against the warehouse, so after the history import the HF rows overlap arXiv: handled downstream (2026-10-20) -- `trends` counts `hf` rows only as the `hf` / `hf_upvotes` attention columns (never `posts` / engagement / authors / communities / label) and `topic_model` leaves them out of the fit (`fit_exclude_hf_papers`). Whether `hf_upvotes` should become an LSTM input is still open for MS3.
- [ ] Topic sampling: `fit_sample` (50k) is drawn uniformly from HN + arXiv (263,869 eligible; HF is excluded since 2026-10-20), so HN gets only ~17 % of the sample; consider a per-source minimum (e.g. 10k HN).

## Operations (team)

- [ ] Only **one** machine may run the nightly cron against the shared bucket. Decide which; disable or retarget the GitHub Actions workflow "daily HN ingestion" on `main`.
- [ ] `just schedule` on that machine after the team decision.
- [ ] `just gcs-push` fails with the data service account (no bucket-metadata permission): use `gcloud storage cp`, or fix `scripts/sync_gcs.sh`.

## Found in the MS2 code review (2026-10-23)

Noted while commenting the code for the TF review; nothing changed yet.

**Tests**
- [ ] `src/model-training/tests/` never runs: not in the justfile's `tested` list, and the model-training Dockerfile does not copy `tests/`. Also no tests for `api` and `topic_model`.
- [ ] Weak tests: `test_broken_urls_do_not_crash` has an `or` whose second half is always true; `test_prefix_does_not_match_sibling_snapshots` uses the local store, so the GCS name filter in `remote.py` (the real fix) is untested; the arXiv / HF `..._stops_on_failure` tests fail on the last day, so "later days are skipped" is not checked; the HF cap test does not check that the oldest days come first.

**Containers and versions**
- [ ] No `.dockerignore`: the build context (repo root) sends `data/`, `secrets/`, `.env` to the Docker daemon (not copied into images, but slow and risky).
- [ ] Containers run as root (no `USER`), which is why `just reset-data` deletes from inside a container.
- [ ] `GIT_COMMIT` in the images is always `unknown` (compose passes no build args); manifests get the commit from the run-time env instead, which with `just run-gar` is the VM checkout, not necessarily the pulled image.
- [ ] Versions disagree: images / `IMAGE_VERSION` 0.2.0 vs pyproject 0.3.0 (ingestion, trends, rp-common); a different `IMAGE_VERSION` breaks `push_images.sh` (compose always tags `:0.2.0`).
- [ ] `just run` prints `${FRONTEND_PORT:-8080}` without loading `.env`, so a custom port is not shown.

**Pipeline code**
- [ ] ingestion: collectors mark days done while running and `finally` always pushes `state/`; if a source raises in `api` mode, `raw/<sid>` is never pushed, so those days are marked collected but their rows are lost.
- [ ] preprocessing: the `missing_id` check can never fire (`"hn:" + id.astype(str)` gives `"hn:nan"`); dev salt fallback `researchpulse-dev-salt` when `AUTHOR_HASH_SALT` is unset; near-duplicates only compared within one snapshot and among posts with the same first 8 words.
- [ ] topic_model: docstring says `doc_topics.parquet` has `topic_prob`, the code writes only `post_id, topic_id`.
- [ ] api: a Gemini error returns 500 instead of the template answer; `retrieve(topic_id=...)` is unused (all chunks have `topic_id=-1`); the api reads the current `warehouse/posts.parquet`, not the snapshot's, so posts can be newer than the topics.
- [ ] rag: the fingerprint ignores changes to the chunking code.
- [ ] `scripts/eval_hn_filter.py`: `min_points` fallback 10 (collector: 2), only `semantic_threshold` is lowered (not `semantic_threshold_research`, so recall is overstated), CSV file not closed.
- [ ] `scripts/clean_conference_papers.py`: rows with a missing year are counted as kept but never written.

**Frontend**
- [ ] Growth chart: the last weekly bin can hold fewer than 7 days (1,116 days = 159 weeks + 3 days) and looks like a drop; HF is stacked with HN in the dark bars although HF is not volume; HN bars are raw counts, the model uses sample-weighted counts.
- [ ] `esc()` does not escape `'` or URL schemes; arXiv ids, platform names and chart dates are inserted unescaped (pipeline data, low risk).
- [ ] Research-area filter matches substrings ("rl" matches "world"); watchlist is in api memory (lost on restart); `depends_on: [api]` waits for start, not health.

**Docs and repo hygiene**
- [ ] `docs/pipeline.md`: `docker compose run --rm -e SNAPSHOT_ID=<sid> trends` needs `--no-deps`, otherwise upstream stages run again.
- [ ] `docs/experiments.md` Experiment 1 heading still says `topics-baseline-v0.2` (code: v0.3); ingestion docstring still calls the arXiv / HF collectors "in progress".
- [ ] iCloud duplicates `scripts/huggingface/* 2.*` in local checkouts: delete, never commit.
