# Models, experiments and next steps

All experiments run on **real** data collected by the pipeline. Every run appends its results to
`data/experiments/topic_model.jsonl` and `data/experiments/trends.jsonl`; `just evidence` copies them to
`docs/evidence/<snapshot_id>/`.

> **Status (Oct 16).** The only full run so far is `docs/evidence/20261013T191658Z-eb705d/` on the GCP VM.
> It used the **earlier** HN collector (15 keyword queries, stories + comments, last 35 days, no AI/ML filter)
> and the earlier trend model (`trends-baseline-v0.2`, no LSTM). Its numbers are reported below as the first
> real-data baseline. All tables marked *to fill* are produced by the next run with the current collector
> (3-year lagged window, AI/ML filter, popularity tiers) and the LSTM.

## Datasets

| Dataset | Source | Size | Notes |
|---|---|---|---|
| **Hacker News** | Algolia API, AI/ML stories of the past 3 years up to 30 days ago, collected nightly | *to fill* after the next run (the 2026-10-13 run with the earlier collector: 3,304 raw → 3,257 clean documents, 2026-09-08 to 2026-10-13) | real public discussion; no key needed |
| **arXiv** | arXiv API, AI/ML categories | collector in progress | papers per topic per day; also feeds the RAG knowledge base |
| **Hugging Face** | Hub API: models, datasets, daily papers | collector in progress | `HF_TOKEN` optional |
| **Google Trends** | pytrends, keyword × day interest | collector in progress | time series, used as a trend feature, not documents |

Each run appends to `data/warehouse/posts.parquet`. The first HN run backfills 3 years, which gives the
trend models a long daily history from the start; nightly runs (cron, see setup_vm.md) extend it by one day.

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
3. **Next run (*to fill*):** repeat the grid on the filtered 3-year HN data and re-check `min_topic_size`. Also report topic coherence (c_v) and a small human check of topic labels.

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

**Results (*to fill* from `backtest.json` of the next run):**

| scorer | precision@5 |
|---|---|
| **lstm** | – |
| logreg | – |
| rule_score | – |
| popularity / engagement / wow_growth / ma_zscore | – |

For reference, the 2026-10-13 run (earlier collector, no LSTM, only 35 days of data → 8 as-of dates, 4 test
dates, 74 % positive test cases) gave precision@5: popularity 0.25, ma_zscore 0.35, wow_growth 0.50,
rule_score 0.50, logreg 0.80. With so few dates and that many positives the numbers are not reliable,
which is the main reason for the 3-year backfill.

**Known limits:**

1. **Leakage from the topic fit:** topics are fit on the whole warehouse, including dates after t. MS3 will refit topics using only data up to t (rolling refit) or assign new posts with `transform()` on a frozen model.
2. Topic IDs are only stable within one run, so the LSTM is retrained on every run.
3. LSTM hyperparameters (lookback, hidden size, epochs, learning rate) are fixed defaults, not tuned. MS3: time-series cross-validation.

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

1. arXiv, Hugging Face and Google Trends collectors in the pipeline; Google Trends interest as an extra LSTM input for topics whose keywords match.
2. Tune the LSTM with time-series cross-validation; compare with a gradient-boosted-trees baseline; report precision@K, recall and lead time, as defined in MS1.
3. Topic tracking over time (`topics_over_time` or a frozen model with `transform()`) to remove the leakage above; merge and split detection.
4. LLM topic labels and evidence-grounded explanations (Gemini), deployed on Cloud Run.
5. Swap the in-memory watchlist for persistent storage; replace the research-area filter with an embedding classifier.
