# TODO (archived planning notes)

> **Archived: this file is the team's working plan from MS2–MS3 (last broad update 2026-10-27) and is no longer
> maintained.** Many unchecked items below were done later in MS4/MS5 in a different form, were decided against,
> or are obsolete. The current state of the project is in the [README](README.md): [Milestone 5](README.md#milestone-5),
> including [known issues and limitations](README.md#ms5-known-issues-and-limitations), which is the list of what is
> still open.
>
> Future work that is still relevant: a custom domain for the HTTPS app; gating the topic model as well as the
> trend model; separate rankings for paper growth and discussion growth; precision@5 reported per source mix;
> unit tests for the batch entry points of the pipeline containers (preprocessing, topic_model, trends);
> a least-privilege runtime account for the MS3 Cloud Run api (the GKE api already has one).

Plan for MS3 (due 2026-11-12, 10 PM ET, branch `milestone3`), agreed split into four blocks A-D of about 5.5 days each,
plus what is left for later. Updated 2026-10-27. Items marked **(team)** change what a "trend" means or how the shared
data store is operated: decide them together first. Background and reasoning: [docs/experiments.md](docs/experiments.md).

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
- [x] `just push-images` (Artifact Registry): pushed to Bernice's project `researchpulse-511821` on 2026-10-20 (no push permission in the shared project `unique-voice-511517-b8`); pushing to the shared project is obsolete: MS3 images go to Docker Hub
- [x] Review and merge `topic-model-fast` into `milestone2-template` (already an ancestor of `milestone2-template`)
- [x] Hugging Face collector in `src/data-collector/ingestion/sources/huggingface.py` (Yi Yuan / Bernice, merged into `topic-model-fast`); open issues below under **Hugging Face (team)**
- [x] ~~`configs/pipeline.yaml` has the `arxiv:` key twice~~: deleted the first, empty block (Bernice, 2026-10-19)
- [x] Fix links to the removed `data/kb/raw/README.md` (now `data/README.md`) in `README.md` and `docs/setup_vm.md`
- [x] Result figures `docs/evidence/figures/` and comments for the TF review (Dockerfiles, compose, credentials, versioning, models, tests; comments only, no code change), 2026-10-23

## MS3 plan (due 2026-11-12)

Course requirements -> block: (1) W&B + Vertex AI training -> **A**; (2) serverless deployment (Cloud Run) -> **C**
(+ frontend in **D**); (3) Vertex AI Pipelines -> **B**; (4) monitoring / Cloud Logging -> **D**; (5) working API with
docs and tests -> **C** (docs) + **D** (integration test). Deliverables: README with how to reproduce training, deploy,
run the pipeline and call the API, a "Changes from MS2" section, screenshots in `docs/` (W&B run, `curl` against
the deployed service), commit hash on Canvas. Images go to the team's Docker Hub organization (public: no keys in images).

### Decisions first (team, 2026-10-28 meeting)

- [ ] GCP project and region for bucket, Vertex AI and Cloud Run (same region as the bucket).
- [ ] **Who runs the nightly pipeline**: exactly one of VM cron, the GitHub Actions "daily HN ingestion" on `main`,
      KFP, Cloud Run Jobs + Scheduler; disable the others (otherwise two runs write the shared bucket and the api can
      mix outputs of different runs).
- [x] Public access: `--allow-unauthenticated` (allUsers -> run.invoker, 2026-11-04); the watchlist is read-only on the public
      URL (`WATCHLIST_WRITE` unset), the frontend disables the button.
- [ ] Split the label and the ranking by source (HN growth vs paper growth, two lists in the app)? Adds ~1 day to A and D.
- [x] Fine-tuning (TF request): `src/embedding-tuner` fine-tunes the MiniLM retrieval encoder on the paper knowledge
      base (contrastive, time-ordered eval, W&B, Vertex AI custom job). Next: ONNX export + rag/api use the tuned weights.
- [x] Gemini for real: Vertex AI in Haoyang's project (`GOOGLE_CLOUD_PROJECT` != `GCP_PROJECT`), `gemini-3.5-flash` at
      location `global` (2.x names and regional endpoints 404 in Nov 2026); template answer stays as the fallback.

### A. Training, evaluation and experiment tracking (~5.5 days)

- [x] W&B in `trends` and `topic_model`: loss per epoch, precision@5 of every scorer, `pipeline.yaml` params, snapshot ID
      and git sha; jsonl stays the fallback without `WANDB_API_KEY` (key from Secret Manager / job env, never in git or
      an image). (1.5)
- [x] `src/ml-workflow/submit_training.py`: Vertex AI custom job from the Docker Hub image, runs as `trainer-sa`,
      explicit `SNAPSHOT_ID` so the run is reproducible; CPU only (multi-GPU not applicable: explain in the slides). (1.5)
- [x] Save the LSTM weights to `trends/<sid>/` and as a W&B artifact. (0.5)
- [~] (done for LSTM tuning: `trends/tune.py`, `just tune <sid>`, W&B sweep of 12 trials, tuned 0.713 vs default 0.728
      on test, defaults kept, [Experiment 2c](docs/experiments.md#experiment-2c-ms3-lstm-hyperparameter-tuning-with-a-wb-sweep);
      the served backtest and logreg still use the 60/40 split, logreg with embargo is tracked as an ablation: next step)
      **Replace the 60/40 split** by time-ordered train / validation / test with a 7-day embargo between periods for
      **both** logreg and the LSTM (logreg has none today); tune the LSTM on validation with a W&B sweep, run test once;
      report val and test in `backtest.json` / W&B. New numbers are not comparable to MS2's 0.676: say so in the slides. (1)
- [ ] **Next step, not done in MS3:** **arXiv / HN ratio**: report precision@5 separately for HN-dominated and paper-dominated topics; compute the
      `share` feature per source (today scaled by the mostly-arXiv daily total). (0.5)
- [ ] **Next step, not done in MS3:** topic_model: stratified fit sample by source (e.g. >= 10k HN, today ~17 %); strip URLs from HN text before the
      c-TF-IDF keywords (labels like "httpswww..."). (0.5)
- [ ] Stretch (else "next steps"): walk-forward backtest of the LSTM; fit the topic model on the train period only
      (removes the look-ahead leakage).
- Screenshots (done): W&B run (`ms3_wandb_lstm_loss.png`, `ms3_wandb_precision_at_5.csv`), W&B sweep
      (`ms3_wandb_lstm_sweep.png`), Vertex AI custom job "Succeeded" (`vertex-custom-job.png`).

### B. Infrastructure, data and pipeline (~5.5 days)

- [ ] **First, by 10/30 (A, C, D depend on it)**: GCP project, service accounts `trainer-sa` (bucket read/write + Vertex
      AI User) and `api-sa` (bucket read; + Vertex AI User for Gemini), Docker Hub org; rewrite `scripts/push_images.sh`
      for Docker Hub; add `.dockerignore` (no `.env`, `secrets/`, `data/` in the build context); pass the real
      `GIT_COMMIT` / version as build args (images say `unknown` today; versions 0.2.0 vs 0.3.0 disagree); check that
      `rp_common/remote.py` works with ADC and no key file. (2)
- [ ] `src/ml-workflow/pipeline.py` (KFP): preprocessing -> topic_model -> trends (rag optional) as container
      components, memory per step, explicit `SNAPSHOT_ID`, compiled and submitted as a Vertex AI PipelineJob as
      `trainer-sa`; `just pipeline-vertex`; run instructions in the README. (2)
- [x] **HN start date** (done: `start_date` in `configs/pipeline.yaml`, `window()` in `hackernews.py`, tests): give the HN collector a fixed `start_date: 2023-09-01` like arXiv (today a rolling 1095-day
      window starting 2023-10-17, so the 47-day gap never closes and HN topics jump from 0 in Oct 2023, creating fake
      growth labels in training); one run backfills ~1,700 stories; add a test. (0.5)
- [x] ingestion: push `state/` only after `raw/<sid>` is pushed (done: `push_snapshot_then_state`, failed runs push nothing) (in `api` mode a failing source today marks days done
      whose rows never reach the bucket; matters once the pipeline runs unattended). (0.5)
- [ ] preprocessing: fail when `AUTHOR_HASH_SALT` is unset outside dev (no silent fallback to the public dev salt);
      unit test for the GCS name filter in `remote.py` (`test_prefix_does_not_match_sibling_snapshots` only exercises
      the local store). (0.25)
- [~] Apply the nightly-run decision (implemented as `just deploy-nightly`: Cloud Scheduler -> Workflows -> Cloud Run Jobs ingestion -> preprocessing; deployed 2026-11-04, Cloud Scheduler `researchpulse-nightly` runs daily at 03:30 UTC, all runs since 11/07 succeeded (`just nightly-status`, ms3_nightly_status.png); still to do: remove the VM cron / any other scheduler: a full docker compose run with 0.2.0 images still wrote the bucket on 2026-11-11 19:58 UTC): disable the other schedulers; `just schedule` or Cloud Scheduler on the chosen one. (0.25)
- Screenshot: Vertex AI Pipelines run graph, all steps succeeded.

### C. API on Cloud Run (~5.5 days)

- [x] **Chroma index in the bucket**: rag exports its collection (via `col.get()`, so a reused collection works too) to an
      embedded Chroma at `rag/<sid>/chroma/`, pushed with the snapshot; the api pulls it and uses `PersistentClient` when
      `CHROMA_HOST` is unset (chromadb 1.5.9 in both locks); test for the export. Today only `papers.parquet`,
      `chunks.parquet` and the manifest reach the bucket; the vectors live in the VM's Chroma server. (1.5)
- [x] Deploy: bake MiniLM into the api image (`FASTEMBED_CACHE_PATH`, no download on cold start); measure peak memory
      locally with `docker stats` (the api loads all of `warehouse/posts.parquet`; Cloud Run's filesystem counts as
      memory; expect ~4Gi); runs as `api-sa`, no key file; `just deploy-api`. No `--port`: uvicorn already reads `$PORT`. (1.5)
- [~] Long-running instance: `lru_cache(maxsize=1)` for `_load()` and `_retriever()` (4 and 2 snapshots today, each with all
      posts: OOM after a few nightly updates) and delete the previous snapshot's local chroma dir; watch two nightly
      updates being picked up via the 60 s LATEST check (no "restart api" on Cloud Run). (0.5)
- [x] Gemini through Vertex AI as `api-sa` (no `GEMINI_API_KEY` in production); on any LLM error return the template
      answer with `llm_error` and a WARNING instead of a 500; test with a failing client. (1)
- [x] rag fingerprint includes the rag code version; `/api/meta` shows the warehouse and snapshot times (the api reads the
      current `warehouse/posts.parquet`, not the snapshot's). (0.25)
- [x] README endpoint table (purpose, parameters, response) with a `curl` example per endpoint. (0.75)
- [x] Screenshots in `docs/evidence/screenshots/ms3_cloud_run_*.png` (deploy, console, curl, search, explain with Gemini).
      Still open: watch two nightly updates being picked up on Cloud Run without a restart; peak memory in Cloud Run metrics.

### D. Monitoring, frontend and project docs (~5.5 days)

- [x] FastAPI middleware: one JSON log line per request (path, status, latency_ms, severity, httpRequest, trace) ->
      structured fields in Cloud Logging (`rp_common.logging_utils` JSON formatter, automatic on Cloud Run);
      `docs/monitoring.md`: what is monitored, Logs Explorer queries, Cloud Run metrics; `just cloud-logs`. (1)
      Still open: screenshots of Logs Explorer and the Metrics page after the redeploy.
- [x] Data freshness (rules-based monitoring): age of the newest snapshot and rows per stage from the manifests, in
      `/api/meta` and as WARNING logs when stale (done in C's `freshness()`; now a structured WARNING on Cloud Run). (0.5)
- [x] Frontend on Cloud Run: `nginx.conf.template` rendered by the nginx image from `API_UPSTREAM` / `PORT`,
      `proxy_ssl_server_name on`; `scripts/deploy_frontend.sh`, `just deploy-frontend` (runs as `frontend-sa`, no
      roles). (1) Still open: first deploy + screenshot of the public URL.
- [~] Integration test against the deployed URL: `just smoke-cloud` runs `scripts/smoke_test.sh` against both Cloud
      Run URLs (read from gcloud); the public `POST /api/watchlist` is read-only (C). Still open: run it, screenshot. (0.75)
- [~] Frontend fixes: `esc()` (single quotes, URL schemes, unescaped arXiv ids / platform names / chart dates: now a
      public site); growth chart: partial last week, legend that HF is drawn with HN; research-area filter by whole
      words ("rl" matches "world"). (1)
      Status 2026-12-12: `esc()` is gone with the React app (MS4: React escapes every string it renders); the growth
      chart's legend names its two colours (orange = Hacker News / Hugging Face, blue = arXiv papers); the research-area filter now
      matches whole words (`inArea` in `src/frontend-app/src/lib/format.js`: short keywords = the word or its plural,
      longer ones = the start of a word; tests in `format.test.js`). Still open: the topic page's growth chart draws
      the partial last week like a full one (not checked again).
- [~] Docs cleanup: `docs/pipeline.md` (`--no-deps`), `docs/experiments.md` (v0.2 heading), ingestion docstring
      ("in progress"), topic_model docstring (`topic_prob` is not written). (0.25)
      Status 2026-12-12: `docs/experiments.md` (v0.2 = the first grid only) and `docs/data_versioning.md` (model
      versions v0.3 / v0.6) fixed; the ingestion docstring and the `--no-deps` command were already right. Left on
      purpose: `src/model-training/README.md` (line 37 still says `topics-baseline-v0.2`) and the `topic_prob` line
      in the `topic_model/main.py` docstring: a change under `src/model-training/` starts a ~50 min Retrain run on
      merge (`retrain.yml`), so fix them together with the next real change there.
- [x] README: D rows in "Changes from MS2" and "at a glance", §3 app deploy, §5 monitoring (JSON logs, queries), §6–§8;
      `docs/architecture.md` §4 production architecture (two projects, IAM, nightly flow, Cloud Run, monitoring);
      `docs/monitoring.md`. (1)
- Screenshots: Cloud Logging, Cloud Run metrics, frontend URL.

### Timeline

| When | What |
|---|---|
| 10/28 | Meeting: decisions above |
| 10/28-10/30 | B step 1 (project, service accounts, images). Meanwhile local work: A W&B + split, C Chroma export + api caches, D logging middleware + frontend fixes |
| 10/31-11/6 | All blocks in parallel; C shares the api URL, D deploys the frontend and runs the integration test |
| 11/7-11/8 | Screenshots, README sections; D merges |
| 11/9-11/11 | Everyone: slides, explain every block to each other ("I didn't do that part" is not accepted) |
| 11/12 10 PM ET | `milestone3` branch, commit hash on Canvas |

## Later (MS4+), not in the MS3 blocks

- [~] **Precomputed explanations** (Bernice, 2026-12-01): `python -m api.precompute` writes
      `explanations/<trends sid>/explanations.json` for the top 50 topics, `/explain` serves it (`precomputed: true`)
      and caches live answers in memory; tests in `src/api-service/tests/test_precompute.py`. Still open:
  - [ ] run it automatically after `trends` + `rag`: a step in `src/ml-workflow/pipeline.py` (api image, as
        `trainer-sa`, Gemini project in the environment) or a Cloud Run Job in the nightly workflow; until then
        `just precompute-explanations` by hand after a pipeline run.
  - [x] `just precompute-explanations` run in Docker against Gemini (2026-12-03): 50 of 50 topics in about 6.5 min,
        0 LLM failures, pushed to `explanations/20261201T033143Z-8e337e/`. Cost not measured.
  - [ ] the assistant's answers about a topic (`api/chat.py`) still call the LLM every time.

- [x] **Serve the fine-tuned retrieval encoder** (MS3 result: keyword recall@1 0.689 -> 0.778, `docs/experiments.md`
      Experiment 4; ~1 day): (1) embedding-tuner exports `models/embedding/<sid>/onnx/` with `optimum`; (2)
      `rp_common.embeddings.Embedder` gets a "local fastembed model pulled from the bucket" branch, used by rag and api
      only (topic_model keeps the base model so topic ids stay stable); (3) rag rebuilds the index with the model
      version in the collection name (~40 min embedding); (4) api image carries the same ONNX model, redeploy; (5)
      compare `/explain` evidence for a few topics before / after. The index and the query encoder must switch together.
      Done in code (2026-11-30, branch `claude/ms5-serve-minilm-ft-9b02c3`): `torch.onnx` export instead of `optimum`
      (`embtune --export-onnx`, parity cosine 1.000000 through the serving code), model names `models/...` = local
      export, collection `researchpulse_papers_ft-<sid>`, the api builds its query encoder from the rag manifest
      (sha256-checked) and bakes the model (`scripts/stage_models.py`). Result
      ([Experiment 4, MS5](docs/experiments.md#ms5-serving-the-fine-tuned-encoder-2026-11-30)): held-out papers queried
      by their author keywords in the `/explain` question, recall@1 0.319 -> 0.414 over the whole index (fine-tuning
      and the trained 128-token truncation both contribute); the evidence of the top-12 topics keeps 1.75 of 5 papers.
      Still open:
      - [ ] deploy: `just export-embedding-onnx 20261023T064636Z-158194` (uploads the export), `just push-images`,
            `just deploy-api`, then run rag against the bucket (the new api switches with `rag/LATEST`)
      - [ ] a similarity threshold in `/explain`: topics without matching papers (industry / news topics, mean
            similarity < ~0.40) should say so instead of citing loosely related papers
      - [ ] one evidence item per paper (a paper whose abstract spans two chunks can appear twice in the top k)

**MS4 candidates (TF meeting 2026-11-11), in suggested order**
- [ ] **Two rankings instead of one**: "rising in papers" (arXiv volume) and "rising in discussion" (HN + HF articles).
      Minimal change: a second label and a second LSTM training run on the discussion signal only, `trends.json` gets a
      `ranked_by: discussion` list, the dashboard a toggle. Fixes the TODO above about single-source topics and the
      "industry-first" topics (e.g. decision models) that the all-source ranking buries. (A: 1 day, D: 0.5 day)
- [~] **Hugging Face articles / blog as a data source** (ingestion: posts with `platform=hf_article`): a discussion
      signal for the second ranking and a "went mainstream" label; also usable as RAG evidence. (B: 0.5–1 day)
      Done (Bernice, 2026-11-30): collector `hf_articles.py` (blog + community articles since 2023-09-01, titles,
      body text, upvotes, tags; ~2,900 articles), `normalize_hf_articles`, tests, `src/data-collector/README.md`. The rows are
      in the warehouse and get a topic, but trends does not count them yet. Still open:
  - [~] **Discussion ranking = a hot list, not a prediction** (decided 2026-12-01; built 2026-12-11, Bernice):
        `trends/hot.py` writes `trends/<sid>/hot.json` in the trends stage (k-means on the MiniLM embeddings of HN +
        `hf_article` posts, up to 30 topics with >= 3 stories by 7-day heat, Hugging Face weight 2, burst limit, further reading at cosine
        >= 0.7; settings: `pipeline.yaml` -> `trends.hot`), `GET /api/hot` + `GET /api/hot/hf-trending` (`api/hot.py`),
        "Hot right now" on the right of the Emerging trends cards and "Hot articles" (Hugging Face trending, 20) on the
        right of the For you screen, the former Researcher view (`HotRail.jsx`, 2026-12-12). Run on the 2026-12-01 snapshot: 28 topics from
        51,334 HN stories in 12 s. Still open:
    - [~] the hot list used the 7-day-lagged warehouse ("as of" = today - 7) and was only rebuilt at a retrain.
          Built 2026-12-13 (Bernice): a daily list on fresh posts. `ingestion/fresh.py` writes `fresh/<id>/` at the
          end of every ingestion run (last 8 days of HN + HF articles, today's points, embedded),
          `trends/hot.py` saves `trends/<sid>/hot_model.npz` (centroids + usual heat), `python -m trends.hot_fresh`
          writes `hot/<id>/hot.json`, `/api/hot` serves it when it belongs to the served snapshot and is newer;
          `just hot-fresh` runs both steps by hand. Tested with stand-ins for the network. Still open:
      - [ ] not yet run against the real Hacker News API (first `just hot-fresh`), and the first list needs a
            trends snapshot trained after this change (`hot_model.npz`).
      - [ ] the nightly part (third step in `scripts/nightly/workflow.yaml`, Cloud Run Job `researchpulse-hot` in
            `scripts/deploy_nightly.sh`) is written but not deployed or run: `just push-images` +
            `just deploy-nightly <tag>` by someone with the GCP rights, then `just nightly-run` once.
      - [ ] after a retrain promotes a new model the site shows that snapshot's week-old list until the next
            night (or `just hot-fresh`): the daily list belongs to the topics of one model.
    - [ ] no `hf_article` rows in the warehouse until the nightly job runs the `hf_articles` collector (first run
          pages through the whole history, ~280 requests); until then the list is Hacker News only.
    - [~] snapshots made before this change have no `hot.json`: the list shows its empty state until the next
          retrain. `just demo`: done 2026-12-12, the bundled snapshot has a `hot.json` computed for its as-of date
          (how: `demo/data/README.md`), and `scripts/make_demo_snapshot.py` copies the snapshot's own `hot.json`
          from now on.
    - [ ] k-means puts every post in a cluster, so some topics are mixed and labels are c-TF-IDF terms.
        Original plan, for reference: (1) a separate topic model
        fitted on HN + `hf_article` only (today's topics are fitted on a mostly-arXiv sample: one topic holds 24 % of
        all HN stories, only ~26 topics have >= 5 raw HN stories in a week); (2) top 10 topics by the last 7 days'
        activity, HN weighted more than Hugging Face, raw story counts (not `sample_weight`: 47 % of the positive
        labels of an HN-only weighted label come from a single sampled story); (3) **burst limit per
        (author_hash, day, topic): at most 2 posts**, for `community == "hf/community"` only. `hf/blog` and `hf/org`
        (organisations with a paid plan: enterprise / team / plus) are exempt. Consider counting distinct authors
        instead of posts for authors who post every day.
  - [ ] upvotes: `likes_7d` is comparable for nightly-collected posts only; the backfill has totals at collection time.
  - [ ] categories for organisation / community articles (only Hugging Face's own posts carry tags).
- [ ] **Related topics by correlation**: today `related_topics` is keyword overlap of the c-TF-IDF lists; add a
      model on the topic x day series (correlation of weekly growth, lagged, or a small model predicting a topic's
      growth from others') so the detail page shows "topics that usually move with this one". (A: 1 day)
- [x] **Shorter lag for the count features** (30 -> 7 days): volume, authors, share and per-source counts are final on
      the posting day, only engagement needs to settle; collect at T-7 and refresh engagement at T-30. Ablation first:
      lag 7 / 14 / 30 backtests. (A + B: 1.5 days)
      Done (2026-11-30, branch `ms5/lag-7-days`): HN second pass `refresh_engagement()` ->
      `hackernews_engagement.jsonl`, applied by preprocessing to stories already in the warehouse; trends reads
      engagement only once final (`engagement_unsettled_days` = 23); `just lag-ablation <sid>`. Result
      ([Experiment 5](docs/experiments.md#experiment-5-ms5-count-lag-7--14--30-days), a feature ablation on one fixed
      snapshot): LSTM precision@5 0.705 ± 0.014 (lag 30) vs 0.709 ± 0.014 (lag 7) over 3 seeds, logreg 0.583 -> 0.605
      with and without its embargo. Review fixes (2026-11-30): HN done + refresh_pending in one atomic state file
      (`hackernews_state.json`), failed HN blocks reported as partial / failed, a response without `hits` is an error,
      overdue refreshes logged. Still open:
      - [x] deployed 2026-11-30 (images `3a3a320`: nightly jobs, Vertex retrain -> trends `20261130T213629Z-2b0a21`,
            api + frontend); data until 2026-11-23, 23 days pending refresh, first refresh on 2026-12-01
      - [ ] a few weeks after the switch: measure the T-7 vs T-30 effect on the post set (min_points threshold,
            tiers, sampling weights) from `hackernews_engagement.jsonl`
      - [ ] deploy notes from 2026-11-30: `deploy_nightly.sh` re-adds IAM bindings, which an Editor cannot do even
            when they exist (skip existing ones); `.env.example` has `VERTEX_A2=all`, but the Vertex project has CPU
            quota and no A100 (the pipeline then fails with RESOURCE_EXHAUSTED): default to `none` (done 2026-12-12 in
            `.env.example`) and fix the comment and the `--a2` default in `src/ml-workflow/pipeline.py` (still open:
            a change there starts a Retrain run on merge); `.env.example` `GOOGLE_CLOUD_PROJECT` is the Vertex project, but
            `just deploy-api` must keep `unique-voice-511517-b8` (the api's Gemini project)
      - [ ] preprocessing reads only `raw/LATEST`: if it fails one night, that night's raw snapshot (new posts and the
            engagement refresh) is never merged; process every raw snapshot newer than the last merged one
            (careful: pinned Vertex runs move `processed/LATEST`)
      - [ ] mask engagement by each post's actual refresh state instead of by position (the last 23 days)
      - [ ] replaying an old raw snapshot can overwrite newer engagement (`keep="last"`, refresh by id only): keep
            the observation time and accept only newer values
      - [ ] `HN_FORCE_REFETCH` stops at `max_days_per_run` (1,100 of ~1,180 days) and re-samples tiers: give it an
            explicit date range and an engagement-only mode
      - [ ] the refresh query uses `min_points`: a stored story whose points fell below it is not updated
- [x] **Search over posts, not only papers**: `/api/posts/search?q=` embeds the query, finds the nearest warehouse
      posts (embeddings are cached by post_id) and returns a weekly mention curve, so a term that is not yet a topic
      can still be looked up; basis for the MS4 chat / query interaction. (C: 1 day)
- [x] Serve the fine-tuned MiniLM (item above), then re-measure `/explain` with the new index (deployed 2026-12-01: api `de12fde`, rag `20261201T053000Z-mlft01`).

**Evaluation and modeling**
- [ ] Prediction horizon as a parameter (7 / 14 / 30 days; split `short_window` from a new `horizon_days`).
- [ ] Citation counts as long-term validation, never as features (archived in
      `data/external/arxiv/history_v1/…_with_citations.csv`); compare within the same publication month.
- [ ] Check what the LSTM ranks (2026-09-20 ranking: 6 of the top 10 are small HN topics with mostly negative
      week-over-week growth); run-to-run spread next to every precision@5 (four reruns differ by 0.03); ablation with
      and without the `hf` input.
- [ ] **(team)** Let arXiv define the topics and assign HN / HF with `transform()` as attention signals (trend =
      discussion growing relative to paper output); topics are mostly single-source today (361 of 419 > 80 % arXiv),
      so "papers and discussion grow together" is rarely visible; or link HN stories to the papers they cite.

**Topic model and compute**
- [ ] Freeze the topic model (refit monthly / quarterly, nightly `transform()`): stable topic ids, no look-ahead, fast
      nightly runs; needed before a persistent watchlist makes sense.
- [ ] Heavy stages weekly (topic_model, trends, rag), collection nightly; sample by month; larger `fit_sample` or smaller
      `min_topic_size` if small topics are missed; inspect generic topics ("cognitive overload / ai age …").

**Data**
- [ ] HF Daily Papers upvotes depend on when they were collected (history 0–3 years after posting, nightly after 30
      days): check before using `hf_upvotes`; HF models / datasets back on as counts of new artifacts.

**Code, containers and tests**
- [ ] Non-root containers (`USER`); persistent watchlist storage.
- [ ] preprocessing: `missing_id` never fires (`"hn:nan"`); near-duplicates only within one snapshot and among posts with
      the same first 8 words.
- [ ] Tests: arXiv / HF `..._stops_on_failure` fail on the last day (later days skipped is not checked); HF cap test does
      not check oldest-first.
- [ ] One-off scripts: `scripts/eval_hn_filter.py` (`min_points` fallback 10 vs 2, `semantic_threshold_research` not
      lowered, file not closed); `scripts/clean_conference_papers.py` (rows with a missing year counted but not written).
- [ ] `just run` prints `${FRONTEND_PORT:-8080}` without loading `.env`; `just gcs-push` fails with the data service
      account (use `gcloud storage cp` or fix `scripts/sync_gcs.sh`).
- [ ] iCloud duplicates `scripts/huggingface/* 2.*` in local checkouts: delete, never commit.

## Done since MS2

- [x] `just test` runs the `topic_model` and `api` tests (`tested` list, model-training Dockerfile copies `tests/`);
      API unit / smoke tests (`src/api-service/tests/test_api.py`, `scripts/smoke_test.sh`); `test_broken_urls_do_not_crash`
      without the always-true `or` (2026-10-27, `0a28135`).
- [x] Hugging Face: 30-day lag, Daily Papers only for MS2, history imported (17,337 papers), counted as an attention signal
      only, left out of the topic fit (2026-10-19 / 10-20).
- [x] Artifact Registry push to the shared project: obsolete, MS3 images go to Docker Hub.
