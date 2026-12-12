# Models, experiments and next steps

All experiments run on **real** data collected by the pipeline. Every run appends its results to
`data/experiments/topic_model.jsonl` and `data/experiments/trends.jsonl`; `just evidence` copies them to
`docs/evidence/<snapshot_id>/`.

> **Status (Oct 20).** Four real-data runs so far:
>
> | run | data | evidence |
> |---|---|---|
> | 2026-10-13 | earlier HN collector (keyword queries, stories + comments, 35 days, no AI/ML filter), no LSTM | `docs/evidence/20261013T191658Z-eb705d/` |
> | 2026-10-16 | current HN collector, 3 years (45,483 stories), LSTM | logged in `topic_model.jsonl` / `trends.jsonl` of the next folder |
> | 2026-10-18 | HN 45,657 + arXiv 217,771 = 263,428 posts, 2023-09-01 → 2026-09-18, fast topic model | `docs/evidence/20261018T195109Z-3cdfed/` |
| **2026-10-20 (latest)** | **same volume sources + 17,337 Hugging Face papers as an attention signal** (281,206 posts in the warehouse, 2023-09-01 → 2026-09-20) | **`docs/evidence/20261020T064206Z-05709d/`** |
>
> Open items and ideas: [`TODO.md`](../TODO.md).

## Datasets

| Dataset | Source | Size | Notes |
|---|---|---|---|
| **Hacker News** | Algolia API, AI/ML stories of the past 3 years up to 30 days ago, collected nightly | **45,657 stories**, 2023-10-17 → 2026-09-18 (1,068 days, median 37 kept stories per day; low-popularity stories sampled at 20 % with weight 5) | real public discussion; no key needed |
| **arXiv** | arXiv API, cs.AI or cs.LG (incl. cross-lists), by day of first version | **217,771 papers**: history 2023-09-01 → 2026-09-01 (213,374 in the CSV → 213,341 after preprocessing: 15 exact and 7 near duplicates, 11 non-English) + 4,430 collected for 2026-09-02 → 09-18; then one day per night (30-day lag) | papers per topic per day; not part of the RAG knowledge base. Semantic Scholar citation counts (retrieved 2026-10) are kept separately for after-the-fact evaluation only, never as features |
| **Hugging Face** | Hub API: daily papers (models / datasets are implemented but switched off for MS2, `kinds: [paper]`) | **17,337 papers** in the warehouse: Daily Papers history 2023-09-01 → 2026-09-20 imported once from the backfill (`just import-huggingface`), then one day per night (30-day lag); a few hundred keyword-search hits are older (down to 2018) | **attention signal only, not volume**: a daily paper is an arXiv paper that is already counted, so it is left out of `posts`, the label, authors and communities (only the per-day `hf` / `hf_upvotes` columns and the LSTM's `log1p(hf)` input) and out of the topic fit (`fit_exclude_hf_papers`); `HF_TOKEN` optional |

Each run appends to `data/warehouse/posts.parquet` (281,206 posts on 2026-10-20: arXiv 218,079, HN 45,790, Hugging Face 17,337; 263,428 without Hugging Face on 2026-10-18). Both sources stop 30 days
before today, so they end on the same day; nightly runs (cron, see setup_vm.md) extend both by one day.
arXiv makes up 83 % of the posts (250–360 papers per weekday vs a few dozen kept HN stories), which matters for
the trend label (Experiment 2, limits).

## Experiment 1: topic discovery

**Model version:** `topics-baseline-v0.2` for the grid below (2026-10-13); every run from 2026-10-18 on, including the model served today, is `topics-baseline-v0.3`, the fast variant described further down (BERTopic 0.17.4, umap-learn 0.5, hdbscan 0.8, fastembed 0.9).

**Fixed hyperparameters:**

- Embeddings: all-MiniLM-L6-v2 (384-d).
- UMAP: `n_neighbors=15`, `n_components=5`, `min_dist=0`, cosine.
- HDBSCAN: `eom`. Outliers are reassigned by c-TF-IDF (threshold 0.1).
- Vectorizer: 1–2 grams, sklearn stop words plus discussion stop words. `min_df=1`, because the vectorizer runs per topic in c-TF-IDF.
- `random_state=42`.

**Grid** (`TOPIC_EXPERIMENTS=1`; every variant is logged to `data/experiments/topic_model.jsonl`).
First real-data run (2026-10-13, earlier HN collector, 3,257 documents, MiniLM):

| Variant | #topics | outlier fraction | silhouette (cos) | topic diversity | fit s |
|---|---|---|---|---|---|
| BERTopic `min_topic_size=5` | 114 | 0.38 | 0.067 | 0.87 | 34.6 |
| BERTopic `min_topic_size=8` | 45 | 0.30 | 0.062 | 0.87 | 31.5 |
| **BERTopic `min_topic_size=15` (selected)** | **31** | **0.42** | **0.083** | **0.85** | 84.9* |
| KMeans k=6 | 6 | 0 | 0.042 | 0.79 | 3.9 |
| KMeans k=8 | 8 | 0 | 0.042 | 0.83 | 4.3 |
| KMeans k=12 | 12 | 0 | 0.043 | 0.94 | 4.5 |

*Source: `docs/evidence/20261013T191658Z-eb705d/topic_model.jsonl`. \*The first variant fitted in a run includes the numba JIT warm-up for UMAP/HDBSCAN.*

**Takeaways:**

1. On real data the clusters are much less separated than any curated example: silhouette is below 0.1 for every variant, and HDBSCAN leaves 30–40 % of documents as outliers before reassignment.
2. That run's largest topics were off-topic (cars, the war in Ukraine, Apple devices), because the earlier collector kept every story and comment that matched a broad keyword query. This is why the current collector keeps **stories only** and applies the four-rule AI/ML filter (Experiment 3).
3. Repeated on the filtered data below.

**2026-10-16, current HN collector, 45,483 stories, full text, grid:**

| Variant | #topics | outlier fraction (before reassignment) | silhouette (cos) | topic diversity | fit s |
|---|---|---|---|---|---|
| BERTopic `min_topic_size=5` | 981 | 0.44 | −0.015 | 0.89 | 70.7 |
| BERTopic `min_topic_size=8` | 579 | 0.46 | 0.022 | 0.87 | 73.1 |
| **BERTopic `min_topic_size=15` (selected)** | **303** | **0.46** | **0.048** | **0.84** | 123.3* |
| KMeans k=6 / 8 / 12 | 6 / 8 / 12 | 0 | 0.064 / 0.049 / 0.044 | 0.88 / 0.88 / 0.85 | 16–20 |

**2026-10-18, HN + arXiv, 263,428 posts (main result), `topics-baseline-v0.3`:**

| Variant | #topics | outlier fraction (after reassignment) | silhouette (cos) | topic diversity | fit s |
|---|---|---|---|---|---|
| **BERTopic `min_topic_size=15`, fitted on a 50k sample** | **412** | 0 | 0.029 | 0.94 | 390 |

Largest topics: *molecular / protein / drug*, *CoT / LRMs / mathematical*, *GNNs / node / graph*, *FL / federated /
clients*, *governance / agentic AI*, *MLLMs / VLMs / visual*, *PDEs / PINNs*, and one generic HN opinion cluster
(*cognitive overload / AI age*).

**Why a "fast" topic model for this run (`topic-model-fast`).** Embedding the full text of 263k posts ran at
~9–20 posts/s on the VM (e2-standard-4: 2 physical cores), i.e. 5+ hours, because arXiv abstracts are long.
Changes, all in `configs/pipeline.yaml → topic_model`:

- `embed_max_chars: 300`: embed the title + first sentences only (~60 posts/s; 263k posts in 4,400 s, once).
  Keywords (c-TF-IDF) still use the full text.
- Embeddings cached by `post_id` (`data/cache/embeddings/` + bucket): later runs only embed new posts (minutes).
- `fit_sample: 50000`: BERTopic is fitted on a random sample, then every post is assigned with `transform()`;
  outliers go to the nearest topic by embedding similarity (keywords stay those of the sample fit).

**Takeaways (Oct 18):**

1. Topics are mostly coherent research areas, and diversity is high (0.94). Separation stays low
   (silhouette 0.03), as expected for short, overlapping texts.
2. Trade-offs of the fast model: titles + first sentences give coarser topics; a topic needs roughly 80+ posts
   overall to appear in a 50k sample, so very small emerging topics can be missed (raise `fit_sample` or lower
   `min_topic_size` if so).
3. Some HN topic labels contain URL fragments (link text is part of the HN document); strip URLs before the
   c-TF-IDF step.
4. `min_topic_size=15` was chosen on all data (no validation split) and the topic model sees every date, so the
   backtest below has look-ahead leakage (limits).

## Experiment 2: trend model, LSTM vs baselines

**Model version:** `trends-lstm-v0.5`. **Primary model: LSTM** (ranks `trends.json`).

**Label:** a topic is "emerging at as-of date t" if its next-7-day volume is ≥ **1.3×** its last-7-day volume, and ≥ 5 posts.

**Backtest:** every day with 21 days of history before it and 7 days after it is an as-of date. The first 60 % of
as-of dates train the learned models, the remaining 40 % test every scorer. Metric: **precision@5** (share of
the top-5 ranked topics that really grew), averaged over the test dates.

**Scorers:**

| Scorer | What it is |
|---|---|
| **lstm (primary)** | one LSTM shared by all topics. Input: the last 28 days of a topic, 7 features per day (log volume, log engagement, log unique authors, share of the day's posts, log count per source hn / arxiv / hf), standardised on the training set. LSTM with 32 hidden units → last hidden state → logistic output. Loss: binary cross-entropy weighted for class imbalance; Adam (lr 0.001), 20 epochs, batch 256, seed 42. Training as-of dates stop 7 days before the test period (embargo), so no training label overlaps the test period. After the backtest it is refit on all labelled dates to rank the latest day. Written in JAX + optax (no PyTorch). |
| popularity | 7-day volume (MS1 baseline 1) |
| wow_growth | week-over-week growth (MS1 baseline 2) |
| ma_zscore | 7-day mean vs the prior 14 days, as a z-score (MS1 baseline 3) |
| engagement | 7-day points + comments |
| rule_score | z(growth) + 0.5·z(acceleration) + 0.7·z(author growth) + 0.4·z(engagement growth) + 0.3·z(communities) + 0.3·cross-platform − 0.5·[already in the top 20 % by share] |
| logreg | logistic regression (balanced classes, standardised) on the 10 hand-made features, same training dates |

**Why a global LSTM:** each topic alone is a short, sparse series (often 0–3 posts a day), far too little to
train a sequence model on. Pooling the windows of all topics gives one training set of (topic, day) windows,
so the model learns what the weeks before a take-off look like across topics. Volumes are sample-weighted
(HN low-popularity stories count 5×).

**Results.** precision@5 averaged over the test as-of dates (*base rate* = share of topics that really grew,
i.e. the expected precision of a random ranking):

| scorer | 2026-10-16: HN only (45k stories) | 2026-10-18: HN + arXiv (263k posts) | **2026-10-20: + Hugging Face as attention signal (281k posts, 263k count as volume)** |
|---|---|---|---|
| as-of dates (train / test period) | 1,038 (2023-11-07 → 2025-07-20 / 2025-07-21 → 2026-09-09) | 1,086 (2023-09-22 → 2025-07-03 / 2025-07-04 → 2026-09-11) | 1,088 (2023-09-22 → 2025-07-04 / 2025-07-05 → 2026-09-13) |
| base rate (test) | 0.147 | 0.193 | 0.195 |
| **lstm** | 0.522 | 0.704 | **0.676** |
| logreg | 0.456 | 0.588 | 0.582 |
| engagement | 0.228 | 0.230 | 0.232 |
| popularity | 0.120 | 0.148 | 0.150 |
| rule_score | 0.079 | 0.090 | 0.078 |
| wow_growth | 0.045 | 0.086 | 0.078 |
| ma_zscore | 0.055 | 0.040 | 0.051 |

*Source: `docs/evidence/20261018T195109Z-3cdfed/backtest.json` and `trends.jsonl` (2026-10-16 / 10-18 columns), `docs/evidence/20261020T064206Z-05709d/backtest.json` (2026-10-20 column).* LSTM, 2026-10-18 run: 265k training windows
(447k for the final refit on all dates), 20 epochs, 607 s; 2026-10-20 run: 270k windows (456k for the refit), 20 epochs, 405 s + 679 s. In both runs the training loss was still falling at epoch 20.

**Takeaways:**

1. The LSTM is the best scorer in every run (3.5× the base rate with HN + arXiv + Hugging Face as attention signal) and beats the logistic
   regression on the same hand-made features, so the 28-day sequence carries information the 7-day summary
   features do not.
2. The growth-based baselines (week-over-week growth, MA z-score, rule score) score **below** the base rate:
   topics that just grew tend to fall back the next week (logreg gives negative weights to `log_growth` and
   `ma_zscore`, positive to `log_volume` and `log_engagement`).
3. Popularity alone (0.15) is far below the LSTM, so the LSTM does not simply pick the largest topics; still to
   check how large its top-5 topics are, because the label requires ≥ 5 posts next week.
4. Adding arXiv raised every learned scorer, but the label is total volume and arXiv is 83 % of it, so the
   numbers mostly measure *paper* growth (limits below).
5. 2026-10-20 run: Hugging Face rows no longer count as volume, so the label is the same as on 2026-10-18 and the
   baselines (which only read volume / engagement) barely move (0.04 – 0.15 on both). The LSTM went from 0.704 to
   0.676. Three things changed at once (topics refit without the Hugging Face papers, 2 more days of data, the
   LSTM's `hf` input now non-zero for three years), plus training noise, so the drop cannot be attributed to
   Hugging Face; it is still 3.5× the base rate and well above logreg (0.582).

For reference, the 2026-10-13 run (earlier collector, no LSTM, only 35 days of data → 8 as-of dates, 4 test
dates, 74 % positive test cases) gave precision@5: popularity 0.25, ma_zscore 0.35, wow_growth 0.50,
rule_score 0.50, logreg 0.80. With so few dates and that many positives the numbers were not reliable,
which was the main reason for the 3-year backfill.


**Known limits:**

1. **Leakage from the topic fit:** topics are fit on the whole warehouse, including dates after t. MS3 will refit topics using only data up to t (rolling refit) or assign new posts with `transform()` on a frozen model.
2. Topic IDs are only stable within one run, so the LSTM is retrained on every run.
3. LSTM hyperparameters (lookback, hidden size, epochs, learning rate) are fixed defaults, not tuned, and there is
   no validation split (only train / test). MS3: time-ordered train / validation / test, or a walk-forward
   backtest that refits the topic model every 3 months on past data only.
4. **arXiv dominates the training data, and one ranking mixes two kinds of growth.** arXiv is 83 % of posts, but
   topics are mostly single-source (2026-10-20: 361 of 419 topics are > 80 % arXiv, 47 are < 20 %), so an HN
   topic's label is HN growth and is not diluted. The issues are that the global LSTM is trained mostly on paper
   topics (strong weekly and deadline cycles), that paper output and HN discussion are ranked together with one
   1.3x / 5-post threshold at very different volumes (6 of the 2026-10-20 top 10 are small HN topics), and that
   the `share` feature is scaled by the mostly-arXiv daily total. Cross-platform topics are rare because HN titles
   and arXiv abstracts embed far apart. Options (team decision): separate labels per source, shares instead of
   counts, or ranking topics where papers and discussion grow together.
5. One horizon only (7 days). Compare 7 / 14 / 30 days.
6. **Hugging Face is not an independent source.** Daily papers are arXiv papers (17,337 of them, mostly already in
   the arXiv rows), so they are not counted as volume; their only effect is the `hf` input of the LSTM. Whether
   `hf_upvotes` should be an input too, and whether upvotes depend on paper age (history is collected 0 – 3 years
   after posting, nightly after 30 days), is open (MS3).
7. **The ranking favours small, shrinking topics.** In the 2026-10-20 dashboard all top-9 topics have 5 – 31 posts
   in the last 7 days and most have negative week-over-week growth (e.g. −88 %, −51 %, −48 %) while the LSTM gives
   P(grow) ≥ 0.87. Some topic labels are URL fragments or HN jokes (`httpswww…`, "claude / unicorns / rainbows"). The
   backtest precision (0.68) is an average over all as-of dates, not a statement about this day's top-5; we have
   not yet looked at which topics the LSTM favours (TODO.md, Evaluation).

## Experiment 2b (MS3): tracked with W&B, two ablations

**Setup.** Same trend model and backtest as Experiment 2, now tracked in Weights & Biases (`rp_common/tracking.py`):
every `trends` / `topic_model` run logs its `pipeline.yaml` parameters, snapshot id, git sha, the LSTM loss per
epoch (`lstm/backtest_loss`, `lstm/refit_loss`), precision@5 of every scorer, and the LSTM weights
(`trends/<sid>/lstm.npz`) as a model artifact. Without `WANDB_API_KEY` the stages behave exactly as before
(`experiments/*.jsonl` only).

**Data.** Snapshot `20261023T064636Z-158194`: 282,424 posts, 421 topics, 1,091 as-of dates
(train 2023-09-22 → 2025-07-06, test 2025-07-07 → 2026-09-16), base rate (test) 0.195.

**Reproduce.** `just experiments 20261023T064636Z-158194` (three local runs, W&B group = the snapshot id; results
in `experiments/trends_runs/`, the served `trends/<sid>/` is not touched). Switches: `TRENDS_LOGREG_EMBARGO=1`,
`TRENDS_LSTM_USE_HF=0` (also `trends.logreg_embargo` / `trends.sequence_model.use_hf` in `configs/pipeline.yaml`).

| run (W&B) | change | logreg | **lstm** | engagement | popularity | rule_score | wow_growth | ma_zscore |
|---|---|---|---|---|---|---|---|---|
| `trends-baseline` | none (MS2 settings) | 0.5716 | **0.6737** | 0.222 | 0.138 | 0.102 | 0.090 | 0.047 |
| `trends-logreg-embargo` | logreg training dates stop 7 days before the test period, like the LSTM | 0.5698 | 0.6737 | 0.222 | 0.138 | 0.102 | 0.090 | 0.047 |
| `trends-lstm-no-hf` | LSTM without the Hugging Face input (`log1p(hf)`), 6 instead of 7 features | 0.5716 | **0.6796** | 0.222 | 0.138 | 0.102 | 0.090 | 0.047 |

Raw numbers exported from W&B: [`ms3_wandb_precision_at_5.csv`](evidence/screenshots/ms3_wandb_precision_at_5.csv)

![LSTM training loss per epoch in W&B (blue: baseline; the logreg-embargo run trains the same LSTM and is hidden under it; green: without the HF input)](evidence/screenshots/ms3_wandb_lstm_loss.png)

**Takeaways:**

1. **Embargo for logreg: 0.5716 → 0.5698 (−0.002).** The missing embargo in MS2 did not inflate the logistic
regression: it removes only the last 7 of ~650 training dates. The LSTM vs logreg comparison of Experiment 2
stands; both now use the same embargo when `logreg_embargo: true`.
2. **LSTM without the Hugging Face input: 0.6737 → 0.6796 (+0.006).** Smaller than the run-to-run spread of the LSTM
(0.676 – 0.704 over four MS2 runs), so the `hf` attention signal adds nothing measurable to the LSTM in its current
form (daily paper counts per topic). Keep it off the critical path; revisit with `hf_upvotes` or as a separate
attention label.
3. The baselines are identical in all three runs (they do not use either switch), which confirms the three runs see
the same data and split.
4. The training loss is still falling at epoch 20 in every run (W&B loss curves), so the fixed `epochs: 20` is
probably too low; tune epochs / hidden size on a validation period next (W&B sweep).

## Experiment 2c (MS3): LSTM hyperparameter tuning with a W&B sweep

**Question.** The LSTM hyperparameters used so far (`epochs` 20, `hidden` 32, `learning_rate` 0.001, `lookback` 28,
`batch_size` 256) were untuned defaults. Are they good, or does tuning help?

**Method** (`trends/tune.py`, run with `just tune 20261023T064636Z-158194 12`):

- As-of dates in time order: **train** 2023-09-22 → 2025-06-29 (647 dates), **validation** 2025-07-07 → 2026-02-09
  (218), **test** 2026-02-10 → 2026-09-16 (219), with a 7-day embargo before validation and before test so no training
  label looks into a later period. Base rate (share of topics that grew): validation 0.186, test 0.205.
- W&B Bayesian sweep (`jcm9lahn`, 12 trials) over `epochs` {20, 40, 60}, `hidden` {16, 32, 64}, `learning_rate`
  log-uniform 3e-4 – 3e-3, `lookback` {14, 28, 42}, `batch_size` {256, 512}. Every trial trains on the train dates
  and is scored by precision@5 on the **validation** dates only.
- The best trial and the current defaults are then each retrained on train + validation and evaluated **once** on
  the test dates (W&B run `lstm-tuned-final`; `experiments/lstm_tuning/<sid>/best.json` and `lstm_tuned.npz` in the bucket).

**Sweep trials** (sorted by validation precision@5):

| trial | epochs | hidden | lookback | learning rate | batch | val precision@5 |
|---|---|---|---|---|---|---|
| sweep-11 (best) | 20 | 64 | 42 | 4.0e-4 | 512 | **0.669** |
| sweep-7 | 20 | 32 | 42 | 4.4e-4 | 512 | 0.664 |
| sweep-9 | 20 | 64 | 42 | 3.4e-4 | 512 | 0.663 |
| sweep-6 | 20 | 64 | 28 | 3.4e-4 | 256 | 0.661 |
| sweep-3 | 20 | 32 | 28 | 3.0e-4 | 256 | 0.655 |
| sweep-10 | 40 | 64 | 42 | 3.0e-4 | 512 | 0.645 |
| sweep-12 | 60 | 32 | 42 | 5.2e-4 | 256 | 0.607 |
| sweep-8 | 40 | 64 | 28 | 3.2e-4 | 256 | 0.607 |
| sweep-1 | 60 | 64 | 42 | 3.5e-4 | 512 | 0.589 |
| sweep-4 | 60 | 64 | 42 | 3.9e-4 | 512 | 0.568 |
| sweep-5 | 60 | 16 | 14 | 1.9e-3 | 256 | 0.560 |
| sweep-2 | 40 | 64 | 42 | 2.2e-3 | 512 | 0.474 |

**Final comparison on the test period** (evaluated once, same training dates):

| model | test precision@5 |
|---|---|
| **defaults** (epochs 20, hidden 32, lr 0.001, lookback 28, batch 256) | **0.728** |
| tuned (best sweep trial: epochs 20, hidden 64, lr 4.0e-4, lookback 42, batch 512) | 0.713 |
| random ranking (base rate) | 0.205 |

![W&B sweep: validation precision@5 per trial, parameter importance, parallel coordinates](evidence/screenshots/ms3_wandb_lstm_sweep.png)

**Takeaways:**

1. **Tuning does not beat the defaults** on the held-out test period (0.713 vs 0.728; the difference is smaller than
   the run-to-run spread of about 0.03). The defaults stay in `configs/pipeline.yaml`; they are now a checked choice
   rather than an untuned guess.
2. **More epochs overfit.** All five best trials use 20 epochs (0.655 – 0.669 on validation); 40 and 60 epochs reach
   a lower training loss (e.g. 0.65 vs 0.98) but a worse validation score (0.47 – 0.65). The training loss that is
   still falling at epoch 20 (Experiment 2b) is therefore not a reason to train longer.
3. **Learning rate matters most** (W&B parameter importance): the two trials with a high rate (≥ 1.9e-3) are the
   worst. A larger model (`hidden` 64) and a longer window (`lookback` 42) help slightly on validation, but the gain
   does not carry over to the test period.
4. The test period here is the last 20 % of as-of dates, so these numbers are not directly comparable with the
   backtest of Experiment 2 (last 40 %).
5. Limits: 12 trials and one seed per trial; the sweep's learning-rate range (3e-4 – 3e-3) did not include a trial
   at exactly the default 0.001, which was only evaluated in the final comparison.

## Experiment 4 (MS3): fine-tuning the retrieval encoder

**Question.** The explanations in `/api/topics/{id}/explain` are only as good as the papers the retriever finds.
Does fine-tuning the generic `all-MiniLM-L6-v2` encoder on our own NeurIPS / ICML / ICLR papers improve retrieval,
in particular for keyword-style queries (the api searches the index with a topic's keywords)?

**Method** (`src/embedding-tuner`, `just train-vertex --stage embedding`). Pairs without labels: (title, abstract)
for every paper, with half of the training queries replaced by a keyword list made from the title. In-batch-negatives
contrastive loss (MultipleNegativesRankingLoss), batch 32, AdamW 2e-5, linear warm-up / decay, 1 epoch, max 128 tokens.
Time-ordered split: train = papers up to 2024, held-out = 2025+ papers; 3,000 held-out papers form the retrieval
corpus and every held-out query must find its own abstract. Metrics recall@1 / @5 / @10 and MRR, computed with the
base model first, then with the fine-tuned one, on the same set. Seed 42; snapshot id and git sha in the W&B run.

**Result** (rag snapshot `20261023T064636Z-158194`, 31,088 papers → 12,621 training pairs, 3,000 held-out 2025+
papers; Vertex AI custom job on e2-standard-8, 394 steps in 15.6 min, final loss 0.12; W&B run
`embedding_tune-20261023T064636Z-158194`, numbers from `models/embedding/<sid>/metrics.json`):

| query style | model | recall@1 | recall@5 | recall@10 | MRR |
|---|---|---|---|---|---|
| title | base | 0.789 | 0.914 | 0.943 | 0.847 |
| title | fine-tuned | **0.862** | **0.951** | **0.970** | **0.903** |
| keywords | base | 0.689 | 0.843 | 0.885 | 0.760 |
| keywords | fine-tuned | **0.778** | **0.897** | **0.929** | **0.834** |

One epoch on our own papers lifts recall@1 by 7 points for title queries and by 9 points for keyword queries, the
style the api actually uses; the base model is weakest exactly there (0.689), so the fine-tuning helps most where
it matters. The held-out papers are from years the model never saw in training, so the gain is not memorization.

**Decision (MS3).** Keep the fine-tuned model as `models/embedding/<sid>/minilm-ft/` in the bucket. Serving still
used the base model (fastembed / ONNX); the next step was an ONNX export of the fine-tuned weights, a rebuild of the
Chroma index with it, and the same before / after comparison on the api's real topic-keyword queries (below).

### MS5: serving the fine-tuned encoder (2026-11-30)

**What changed** (details in `src/embedding-tuner/README.md`, `src/rag-indexer/README.md`, `src/api-service/README.md`).
`embtune.main.export_onnx()` exports `minilm-ft/` to `models/embedding/<sid>/onnx/` (the transformer with token
embeddings as output, like the base model's ONNX; tokenizer unchanged, so truncation at the trained 128 tokens; mean
pooling + normalize applied by fastembed). The parity check embeds the same texts with PyTorch and with the serving
code: min cosine **1.000000**, max abs difference 1.7e-7, and the export is deterministic (the same `model.onnx`
bytes, sha256 `4128c704ee4f…`, from macOS and from the tuner's Docker image). `rag.embedding_model` =
`models/embedding/20261023T064636Z-158194/onnx`; the index is the collection `researchpulse_papers_ft-20261023T064636Z-158194`,
and the api embeds `/explain` and `/api/search` queries with the model the rag manifest names (sha256-checked), so
index and query encoder switch together. `topic_model` and post search keep the base model.

**Setup.** "Before" is the served index `rag/20261123T194217Z-f1a2ce` (base MiniLM through fastembed, which truncates
at **256** tokens). The other indexes were rebuilt locally from the same knowledge base (31,090 papers, 41,631
chunks, same chunking); rebuilding with the base model and the new code reproduces the served index exactly (same
collection name and fingerprint, vector cosine 1.000000), so the differences below come from the encoder only.
Truncation is a confound: the fine-tuned model was trained (and is served) at 128 tokens, and a chunk (title +
abstract) has a median of 249 tokens (81 % are longer than 128, 45 % longer than 256). Two ablation indexes separate
the two effects: the base model at 128 tokens and the fine-tuned model at 256 tokens. Embedding the 41,631 chunks
takes ~2 min with the fine-tuned model at 128 tokens vs ~4.4 min with the base model at 256 (342 vs 159 chunks/s,
onnxruntime on an M5 Pro).

**Recall@k on held-out papers.** 3,000 papers from 2025-2026 (never seen by the fine-tuning, which trained on papers up
to 2024), seed 42; each must be found in the **whole** index (41,631 chunks, all years; a hit = any chunk of the
paper in the top k, exact search over the stored vectors). Four query styles: the title; the title as a keyword list
(`keywordize`, the tuning's own query style); the paper's **author keywords** from the OpenReview data (not in the
indexed text and never used in training, the closest stand-in for the topic keyword lists the api sends); and the
author keywords inside the `/explain` question ("Why are researchers discussing ...?"). recall@1 / recall@10
(binomial standard error ~0.009 at n = 3,000):

| query style | base, 256 tokens (MS4, served) | base, 128 tokens | **fine-tuned, 128 tokens (MS5)** | fine-tuned, 256 tokens |
|---|---|---|---|---|
| title | 0.840 / 0.969 | 0.940 / 0.991 | **0.973 / 0.998** | 0.927 / 0.992 |
| title keywords | 0.691 / 0.897 | 0.826 / 0.948 | **0.908 / 0.977** | 0.853 / 0.966 |
| author keywords | 0.359 / 0.656 | 0.404 / 0.673 | **0.424 / 0.705** | 0.415 / 0.702 |
| author keywords, `/explain` question | 0.319 / 0.620 | 0.372 / 0.650 | **0.414 / 0.688** | 0.394 / 0.680 |

- The title-based rows overstate every gain: the indexed chunk starts with the title, so the query is part of the
  document, and at 128 tokens the title weighs more (base at 128 tokens already gains 10-14 points). This is not the
  api's situation.
- With author keywords in the `/explain` question, the served-to-MS5 change is recall@1 **0.319 → 0.414** (+9.5
  points) and recall@10 0.620 → 0.688. Fine-tuning and shorter truncation both contribute and overlap: fine-tuning adds
  +4.2 points at 128 tokens and +7.5 at 256, the shorter truncation +5.3 for the base model and +2.0 for the
  fine-tuned one.
- The fine-tuned model is better at the 128 tokens it was trained with than at 256 in every row, so the export keeps
  the trained truncation (`embedding_tune.onnx_max_length: 0`).

**`/explain` evidence** for the dashboard's top 12 topics (trends snapshot `20261116T033031Z-81340a`, the api's query
"Why are researchers discussing <top-5 keywords>?", k = 5). The MS5 index keeps on average **1.75 of the 5** papers of
the served one (base at 128 tokens: 2.5, fine-tuned at 256: 2.2), so the evidence Gemini sees changes substantially.
A lexical proxy (share of evidence papers containing one of the topic's top-5 keywords) is 0.633 for both and cannot
separate them. Reading the titles: for the 8 research topics the MS5 evidence is as on-topic or more; clearest are
"ai video" (served: 2 of 5 about video, plus an AGI-claims position paper and one data-provenance paper twice; MS5:
4 video-reasoning papers, one of them twice), imitation learning (served: a paper on false in-context
demonstrations for LLMs; MS5: 5 imitation-learning papers) and DPO (MS5: 5 DPO / preference-optimization papers;
served: 4 and an RL-distillation paper); "robots" is mixed (2-3 off-topic papers in both). The 4
industry / news topics (Meta / Instagram scams, "codex / opus", "claude / char array", "price analysis / kimi k3")
have no matching papers in the knowledge base: both encoders return loosely related papers with a mean similarity
below 0.40 (research topics: 0.39-0.70), and fine-tuning does not change that.

**`/api/search`** (6 queries, top 3): on-topic before and after; the fine-tuned model mostly re-ranks and swaps one
paper, e.g. "Towards Thinking-Optimal Scaling of Test-Time Compute" for the inference-time reasoning question and
"AgentNoiseBench: tool-using LLM agents" instead of a latency-decision paper for "LLM agents tool use benchmark".

**Decision (MS5).** Serve the fine-tuned model at 128 tokens. Deployment order: upload the export
(`just export-embedding-onnx 20261023T064636Z-158194`), `just push-images` (bakes it into the api image),
`just deploy-api`, then run rag: the new api follows the rag manifest, so it serves the old index with the base model
until `rag/LATEST` moves and then switches by itself. Follow-ups: a similarity threshold so that topics without
matching papers (similarity < ~0.40) say so instead of citing loosely related papers; one evidence item per paper (a
paper whose abstract spans two chunks can appear twice in the top 5, with either encoder).

**Deployed 2026-12-01.** ONNX export uploaded (`model.onnx` sha256 `4128c704ee4f…`), images `de12fde` (the api image
carries the encoder), api revision `researchpulse-api-00012`, then the rag stage rebuilt the index with the fine-tuned
model as `rag/20261201T053000Z-mlft01` (41,631 chunks, embedding 139 s on a laptop) and moved `rag/LATEST`; the api
switched by itself (log: `rag query encoder: models/embedding/20261023T064636Z-158194/onnx`, baked copy, no download).
`just smoke-cloud` passed. Rollback: point `rag/LATEST` back to `20261123T194217Z-f1a2ce` (base model).

**Reproduce.** Results in `docs/evidence/rag_encoder_20261123T194217Z-f1a2ce/` (`compare_rag_encoders.json`: every
number and title above; the local rag manifest, retrieval examples and log of the MS5 index; `onnx_export.json`).
Export: `cd src/embedding-tuner && DATA_ROOT=<folder> uv run --locked python -m embtune.main --export-onnx
--snapshot-id 20261023T064636Z-158194` (`EMBTUNE_ONNX_MAX_LENGTH=256` for the ablation). Index:
`cd src/rag-indexer && DATA_ROOT=<folder with kb/raw and models/> SNAPSHOT_ID=<new id> uv run --locked python -m rag.main`
(no `DATA_BUCKET`: nothing is pushed). Comparison: `uv run --locked --project src/rag-indexer python
scripts/compare_rag_encoders.py --index base256=<served rag/<sid>> --index ft128=<local rag/<sid>> ... --kb <kb/raw>
--topics topics.json --trends trends.json --out results.json`.

## Experiment 5 (MS5): count lag 7 / 14 / 30 days

**Question.** Until MS4 every source was collected 30 days after posting, so that HN points and comment counts had
settled, and the dashboard ranked the week that ended a month ago. But which stories exist, and so every count the
models read (volume, unique authors, share, per-source counts), is final on the posting day; only the engagement
(points + comments, HN only) keeps growing. Can we collect at T-7 and fetch the engagement again at T-30
(TODO.md, MS4 candidates) without losing precision?

**What changes for the models.** With a count lag of L days and the engagement refresh at 30 days, the engagement of
the last 30 − L days of the data is not final. The models never read it (`trends.engagement_unsettled_days`,
derived from the ingestion config): the logreg / rule_score engagement features take the last 7 final days (the 7
days ending at t − (30 − L)), the `engagement` baseline ranks by the same, and the LSTM's engagement input is zero
for the last 30 − L days of every 28-day window, in training and scoring alike. Volume, authors, share, per-source
counts and the label are unchanged. So the backtest is a **feature ablation on one fixed snapshot**: it measures
the cost (or gain) of not using the most recent engagement, given the posts as they were collected at T-30. It is
**not** a replay of production at a 7-day lag (see "Limits" below), and the benefit, a ranking 30 − L days fresher,
is not in the metric.

**Data.** Snapshot `20261116T033031Z-81340a` (the topic model served since 2026-11-16): 297,037 posts with a topic,
416 topics, 1,115 as-of dates, train 2023-09-22 → 2025-07-21, test 2025-07-22 → 2026-10-10, base rate (test) 0.200.

**Reproduce.** `just lag-ablation 20261116T033031Z-81340a` (`TRENDS_COUNT_LAG_DAYS` = 30 / 14 / 7, results in
`experiments/trends_runs/<sid>__lag<L>/`; the served `trends/<sid>/` is not touched). Local run without the bucket:
`DATA_ROOT=<folder with warehouse/ and topics/<sid>/> SNAPSHOT_ID=<sid> TRENDS_EXPERIMENT=lag7 TRENDS_COUNT_LAG_DAYS=7
uv run --locked python -m trends.main` in `src/trend-scoring` (about 5 minutes per run on a laptop).

precision@5 on the test dates (LSTM seed 42 = the configured seed):

| count lag | engagement not final | **lstm** | logreg | engagement | rule_score | popularity | wow_growth | ma_zscore |
|---|---|---|---|---|---|---|---|---|
| 30 days (MS4) | 0 days | **0.6951** | 0.5830 | 0.2359 | 0.0888 | 0.1256 | 0.0874 | 0.0507 |
| 14 days | 16 days | **0.7157** | 0.5973 | 0.2646 | 0.0874 | 0.1256 | 0.0874 | 0.0507 |
| **7 days (MS5)** | 23 days | **0.7117** | 0.6054 | 0.2816 | 0.0830 | 0.1256 | 0.0874 | 0.0507 |

The LSTM moves between seeds, so the same three runs were repeated with `trends.sequence_model.seed` 1 and 2 (the
other scorers do not depend on the seed and are identical in every repeat):

| count lag | LSTM seed 42 | seed 1 | seed 2 | **mean ± sd** | logreg | logreg, embargo on |
|---|---|---|---|---|---|---|
| 30 days (MS4) | 0.6951 | 0.7206 | 0.6987 | **0.705 ± 0.014** | 0.5830 | 0.5830 |
| 14 days | 0.7157 | 0.6749 | 0.7099 | **0.700 ± 0.022** | 0.5973 | 0.5982 |
| **7 days (MS5)** | 0.7117 | 0.7215 | 0.6937 | **0.709 ± 0.014** | 0.6054 | 0.6049 |

`logreg_embargo` is `false` in `configs/pipeline.yaml`, so in the first nine runs the labels of the last 7 logreg
training dates reach into the test period. The last column reruns the three lags with `TRENDS_LOGREG_EMBARGO=1`
(training dates stop 7 days before the test period, like the LSTM); the LSTM and the other scorers are unchanged by
this switch.

**Takeaways:**

1. **LSTM: no measurable difference, 0.705 ± 0.014 (lag 30) vs 0.709 ± 0.014 (lag 7).** The gap is well inside the
   spread between seeds (sd 0.014 – 0.022). On this snapshot, hiding the last 23 days of engagement does not visibly
   hurt the LSTM; three seeds cannot show that the two are equivalent.
2. **logreg: 0.583 → 0.605, with and without the embargo** (0.583 → 0.6049 with `TRENDS_LOGREG_EMBARGO=1`), so the
   missing embargo is not what moves it. The `engagement` baseline goes 0.236 → 0.282. Both are deterministic, so
   this is not seed noise, but it is one snapshot and one test period with no interval: read it as "no loss", not as
   a proven gain. A possible reason: a burst of HN points in the last week is often the peak of a spike that falls
   back (the same mean reversion that puts `wow_growth` below the base rate); not tested.
3. **With no engagement hidden (lag 30) the new code matches the served backtest of this snapshot** for lstm
   (0.6951), logreg (0.583) and engagement (0.2359), so the new code path changes nothing in that case.
   popularity / wow_growth / ma_zscore differ in the third decimal (0.1256 vs 0.1274 served, …): these rank by counts
   with many ties, and the tie order differs between the laptop (arm64) and the Linux container.

**Limits (what this backtest does not show).**

- **The post set is the one collected at T-30.** At a 7-day lag, the `min_points` threshold, the day-relative
  popularity tiers and the low-tier sampling weights are applied to points at T-7, which can add or drop stories and
  change their weights, and so change the counts and the labels. This is not simulated (we have no historical T-7
  samples). HN stories get most of their points in the first day or two, so the effect should be small; measure it
  after the switch by comparing the T-7 and T-30 points of the same stories (`hackernews_engagement.jsonl` vs the
  first collection).
- **The topic model was fitted on the warehouse that covers the test period** (the served snapshot), a look-ahead
  that applies to every lag alike (TODO.md: fit the topic model on the training period only). The comparison between
  lags is fair, the absolute numbers are optimistic.
- **One snapshot, one test period, three LSTM seeds.**
- **Production masks by position** (the last 23 days of the data), which assumes the T-30 refresh happened on time.
  A refresh that fails stays pending, is retried every night and is logged as `HN engagement refresh overdue` after
  2 days; masking by each post's actual refresh state is a possible next step.
- The benefit is not in the metric: the live ranking describes the week that ended 7 days ago instead of 30 days ago.

A full validation needs T-7 / T-30 samples as they were visible at the time (available a few weeks after the
switch) and a topic model fitted on the training period only.

Raw outputs of all twelve runs (`backtest.json`, logs, `summary.csv`):
[evidence/lag_ablation_20261116T033031Z-81340a/](evidence/lag_ablation_20261116T033031Z-81340a/).

**Decision.** Count lag 7 days with the engagement refresh at 30 days (`configs/pipeline.yaml`: every source
`window_end_days_ago: 7`, `hackernews.engagement_refresh_days_ago: 30`), `MODEL_VERSION` `trends-lstm-v0.6`: no
measurable loss in this backtest, a ranking 23 days fresher. Check the T-7 vs T-30 effect on the post set after the
switch. The first nightly run after the switch catches up the 23 days between the two lags (`max_days_per_run` caps
arXiv and Hugging Face at 60 days per run).

**Deployed 2026-11-30** (images `3a3a320`). The first nightly run collected 24 days per source (HN 1,614 stories, arXiv
7,165 papers, Hugging Face 872; data until 2026-11-23); the day that had just turned 30 was collected as final and the
other 23 days wait for the refresh (`state/hackernews_state.json`). The Vertex pipeline then refit the topics and
trends (snapshot `20261130T213629Z-2b0a21`): served backtest with the 7-day lag, test 2025-08-13 → 2026-11-16, base
rate 0.200, LSTM precision@5 0.700, logreg 0.603, engagement 0.274.

## Experiment 3: Hacker News AI/ML filter (to run)

**Question.** HN stories are kept only if they are about AI/ML (see [src/data-collector/README.md](../src/data-collector/README.md#hacker-news-collection-logic)). How much does each rule add, and where should the semantic threshold be?

**Method.** `just eval-hn-sample` pulls *all* stories with ≥ 2 points for 3 days (kept and rejected), applies the four rules and writes 200 random stories to `docs/hn_filter_sample.csv`. Two team members label each story 1 (AI/ML) or 0; disagreements are resolved together. `just eval-hn-score` then reports precision, recall and F1 for:

| filter | precision | recall | F1 |
|---|---|---|---|
| domain + arXiv category + keyword | – | – | – |
| + semantic ≥ 0.40 | – | – | – |
| + semantic ≥ 0.45 (current) | – | – | – |
| + semantic ≥ 0.50 | – | – | – |

**Decision.** Set `semantic_threshold` in `configs/pipeline.yaml` to the best F1, and add frequently missed names to `ai_terms`.

## Next iteration (MS3)

The full list with reasoning is in [`TODO.md`](../TODO.md). Main points:

1. Hugging Face: switch models / datasets back on (count new artifacts, not likes / downloads); decide on `hf_upvotes` as a model input.
1. Time-ordered train / validation / test split and a walk-forward backtest; prediction horizons of 7 / 14 / 30 days;
   Semantic Scholar citation counts as a long-term (after-the-fact) validation of the topics flagged early.
1. Redefine the label so paper output and discussion are not ranked as one kind of growth (see limits).
2. Tune the LSTM with time-series cross-validation; compare with a gradient-boosted-trees baseline; report precision@K, recall and lead time, as defined in MS1.
3. Topic tracking over time (`topics_over_time` or a frozen model with `transform()`) to remove the leakage above; merge and split detection.
4. LLM topic labels and evidence-grounded explanations (Gemini), deployed on Cloud Run.
5. Swap the in-memory watchlist for persistent storage; replace the research-area filter with an embedding classifier.
