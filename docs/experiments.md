# Models, experiments and next steps

All experiments run on **real** data collected by the pipeline. Every run appends its results to
`data/experiments/topic_model.jsonl` and `data/experiments/trends.jsonl`; `just evidence` copies them to
`docs/evidence/<snapshot_id>/`.

> **Status (Oct 18).** Three real-data runs so far:
>
> | run | data | evidence |
> |---|---|---|
> | 2026-10-13 | earlier HN collector (keyword queries, stories + comments, 35 days, no AI/ML filter), no LSTM | `docs/evidence/20261013T191658Z-eb705d/` |
> | 2026-10-16 | current HN collector, 3 years (45,483 stories), LSTM | logged in `topic_model.jsonl` / `trends.jsonl` of the next folder |
> | **2026-10-18 (main result)** | **HN 45,657 + arXiv 217,771 = 263,428 posts**, 2023-09-01 → 2026-09-18, fast topic model | **`docs/evidence/20261018T195109Z-3cdfed/`** |
>
> Open items and ideas: [`TODO.md`](../TODO.md).

## Datasets

| Dataset | Source | Size | Notes |
|---|---|---|---|
| **Hacker News** | Algolia API, AI/ML stories of the past 3 years up to 30 days ago, collected nightly | **45,657 stories**, 2023-10-17 → 2026-09-18 (1,068 days, median 37 kept stories per day; low-popularity stories sampled at 20 % with weight 5) | real public discussion; no key needed |
| **arXiv** | arXiv API, cs.AI or cs.LG (incl. cross-lists), by day of first version | **217,771 papers**: history 2023-09-01 → 2026-09-01 (213,374 in the CSV → 213,341 after preprocessing: 15 exact and 7 near duplicates, 11 non-English) + 4,430 collected for 2026-09-02 → 09-18; then one day per night (30-day lag) | papers per topic per day; not part of the RAG knowledge base. Semantic Scholar citation counts (retrieved 2026-10) are kept separately for after-the-fact evaluation only, never as features |
| **Hugging Face** | Hub API: models, datasets, daily papers | collector in progress | `HF_TOKEN` optional |

Each run appends to `data/warehouse/posts.parquet` (263,428 posts on 2026-10-18). Both sources stop 30 days
before today, so they end on the same day; nightly runs (cron, see setup_vm.md) extend both by one day.
arXiv makes up 83 % of the posts (250–360 papers per weekday vs a few dozen kept HN stories), which matters for
the trend label (Experiment 2, limits).

## Experiment 1: topic discovery

**Model version:** `topics-baseline-v0.2` (BERTopic 0.17.4, umap-learn 0.5, hdbscan 0.8, fastembed 0.9).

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

| scorer | 2026-10-16: HN only (45k stories) | **2026-10-18: HN + arXiv (263k posts)** |
|---|---|---|
| as-of dates (train / test period) | 1,038 (2023-11-07 → 2025-07-20 / 2025-07-21 → 2026-09-09) | 1,086 (2023-09-22 → 2025-07-03 / 2025-07-04 → 2026-09-11) |
| base rate (test) | 0.147 | 0.193 |
| **lstm** | **0.522** | **0.704** |
| logreg | 0.456 | 0.588 |
| engagement | 0.228 | 0.230 |
| popularity | 0.120 | 0.148 |
| rule_score | 0.079 | 0.090 |
| wow_growth | 0.045 | 0.086 |
| ma_zscore | 0.055 | 0.040 |

*Source: `docs/evidence/20261018T195109Z-3cdfed/backtest.json` and `trends.jsonl`.* LSTM: 265k training windows
(447k for the final refit on all dates), 20 epochs, 607 s; the training loss was still falling at epoch 20.

**Takeaways:**

1. The LSTM is the best scorer in both runs (3.7× the base rate with HN + arXiv) and beats the logistic
   regression on the same hand-made features, so the 28-day sequence carries information the 7-day summary
   features do not.
2. The growth-based baselines (week-over-week growth, MA z-score, rule score) score **below** the base rate:
   topics that just grew tend to fall back the next week (logreg gives negative weights to `log_growth` and
   `ma_zscore`, positive to `log_volume` and `log_engagement`).
3. Popularity alone (0.15) is far below the LSTM, so the LSTM does not simply pick the largest topics; still to
   check how large its top-5 topics are, because the label requires ≥ 5 posts next week.
4. Adding arXiv raised every learned scorer, but the label is total volume and arXiv is 83 % of it, so the
   numbers mostly measure *paper* growth (limits below).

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
4. **The label is dominated by arXiv** (83 % of posts, strong weekly and deadline cycles), so HN discussion is
   diluted. Options (team decision): separate labels per source, shares instead of counts, or ranking topics
   where papers and discussion grow together.
5. One horizon only (7 days). Compare 7 / 14 / 30 days.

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

1. Hugging Face collector in the pipeline.
1. Time-ordered train / validation / test split and a walk-forward backtest; prediction horizons of 7 / 14 / 30 days;
   Semantic Scholar citation counts as a long-term (after-the-fact) validation of the topics flagged early.
1. Redefine the label so arXiv volume does not dominate (see limits).
2. Tune the LSTM with time-series cross-validation; compare with a gradient-boosted-trees baseline; report precision@K, recall and lead time, as defined in MS1.
3. Topic tracking over time (`topics_over_time` or a frozen model with `transform()`) to remove the leakage above; merge and split detection.
4. LLM topic labels and evidence-grounded explanations (Gemini), deployed on Cloud Run.
5. Swap the in-memory watchlist for persistent storage; replace the research-area filter with an embedding classifier.
