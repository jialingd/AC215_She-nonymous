# Baseline models, experiments and next steps

## Datasets

> **Source switch (Oct 15).** The data sources changed from Reddit / X / HN to **arXiv, Meta Kaggle, Hugging Face, Hacker News and Google Trends**, and the RAG knowledge base is now a corpus of NeurIPS / ICML / ICLR + arXiv papers. The numbers below come from the earlier synthetic Reddit/X sample and the HN run on the VM; both experiments will be re-run on the new sources (the new synthetic sample is in `data/sample/`, and `notebooks/eda.ipynb` already uses it).

| Dataset | Source | Size (MS2) | Notes |
|---|---|---|---|
| **Synthetic sample** (`data/sample/`) | `scripts/make_sample_data.py --days 49 --seed 215` | 1,490 raw → 1,022 clean posts (Reddit-like 581, X-like 441; the earlier sample, generated before the source switch), 2026-08-25 to 2026-10-12 | 8 known topics: 3 growing (test-time compute, diffusion LMs, on-device VLMs), 4 flat, 1 fading (SSMs). Gives a **ground truth** for clustering (ARI) and trend detection. Includes junk rows (duplicates, short, Spanish) to exercise preprocessing |
| **Hacker News** | Algolia API, 15 AI/ML queries, stories + comments, last 35 days | collected on the VM run | real public discussion; no key needed |
| **arXiv** | arXiv API, AI/ML categories | collector in progress | papers per topic per day; also feeds the RAG knowledge base |
| **Meta Kaggle** | Kaggle API, Datasets / Competitions / Kernels / ForumTopics tables | collector in progress | needs `KAGGLE_USERNAME` / `KAGGLE_KEY` |
| **Hugging Face** | Hub API: models, datasets, daily papers | collector in progress | `HF_TOKEN` optional |
| **Google Trends** | pytrends, keyword × day interest | collector in progress | time series, used as a trend feature, not documents |

Each run appends to `data/warehouse/posts.parquet`. Daily runs (cron, see setup_vm.md) build up the time series that real backtesting needs.

## Experiment 1: topic discovery

**Model versions:** `topics-baseline-v0.2` (BERTopic 0.17.4, umap-learn 0.5.12, hdbscan 0.8.44, fastembed 0.9.0).

**Fixed hyperparameters:**

- Embeddings: all-MiniLM-L6-v2 (384-d). The offline run used TF-IDF+SVD (128-d).
- UMAP: `n_neighbors=15`, `n_components=5`, `min_dist=0`, cosine.
- HDBSCAN: `eom`. Outliers are reassigned by c-TF-IDF (threshold 0.1).
- Vectorizer: 1–2 grams, sklearn stop words plus discussion stop words. `min_df=1`, because the vectorizer runs per topic in c-TF-IDF.
- `random_state=42`.

**Grid** (`TOPIC_EXPERIMENTS=1`; every variant is logged to `data/experiments/topic_model.jsonl`):

| Variant | #topics | silhouette (cos) | topic diversity | ARI vs truth | fit s |
|---|---|---|---|---|---|
| BERTopic `min_topic_size=5` | 20 | 0.087 | 0.54 | 0.880 | 2.6 |
| BERTopic `min_topic_size=8` | 11 | 0.168 | 0.83 | 0.951 | 2.6 |
| **BERTopic `min_topic_size=15` (selected)** | **8** | **0.229** | **1.00** | **1.000** | 22.5* |
| KMeans k=6 | 6 | 0.150 | 0.92 | 0.587 | 0.2 |
| KMeans k=8 | 8 | 0.229 | 1.00 | 1.000 | 0.2 |
| KMeans k=12 | 12 | 0.210 | 0.98 | 0.706 | 0.2 |

*Source: offline sample run (TF-IDF embeddings), `docs/evidence/local-offline-sample_20261013T182521Z-fe0185/topic_model.jsonl`. \*The first variant fitted in a run includes about 20 s of numba JIT warm-up for UMAP/HDBSCAN.*

**Takeaways:**

1. Smaller `min_topic_size` splits the broad career/advice topic into several sub-topics: more topics, lower silhouette and lower diversity.
2. KMeans only matches BERTopic when k is set to the true number of topics. On real data we do not know k, which is why BERTopic/HDBSCAN is the default.
3. Sample posts are template-generated, so separating them is easy. **Real-data numbers will be lower**, and that is the next measurement.

## Experiment 2: emerging-trend scoring and backtest

**Model version:** `trends-baseline-v0.2`.

**Features per topic at as-of date t:**

- 7-day volume (log), week-over-week growth (log), acceleration (last 3 days vs previous 3)
- moving-average z-score (7-day mean vs the prior 14 days)
- unique-author growth, number of communities, cross-platform flag, share of all posts

**Scorers:**

- **popularity:** 7-day volume (MS1 baseline 1)
- **wow_growth:** MS1 baseline 2
- **ma_zscore:** MS1 baseline 3
- **rule_score:** z(growth) + 0.5·z(acceleration) + 0.7·z(author growth) + 0.3·z(communities) + 0.3·cross-platform − 0.5·[already in the top 20% by share]
- **logreg:** logistic regression (balanced classes, standardized) on all features, trained on the first 60% of as-of dates

**Label:** next-7-day volume ≥ **1.3×** the current 7-day volume, and ≥ 5 posts.

**Backtest:** 21 as-of dates; train 2026-09-15 to 09-26, test 09-27 to 10-05; 26% of test cases are positive.

| Scorer | precision@5 (test) |
|---|---|
| popularity | 0.178 |
| wow_growth | 0.156 |
| ma_zscore | 0.200 |
| rule_score | 0.178 |
| **logreg** | **0.311** |

At the latest date (2026-10-12) the rule score ranks **diffusion LMs #1 and on-device VLMs #2**. Both are true growing topics. The third growing topic, test-time compute, ranks #4: it is already the largest topic, so the "not yet established" penalty pushes it down, which is the behavior we want for "emerging". The fading SSM topic and the flat ViT and career topics are at the bottom.

**Takeaways:**

1. Single-signal baselines are noisy at a weekly horizon. Small topics swing ±40% week to week, so growth-only scoring has low precision.
2. The learned combination (logreg) is about 1.7× better than every hand-made baseline, even with 12 training dates. That supports the MS1 plan to learn the score instead of hand-tuning it.
3. **Leakage caveat:** topics are fit on the whole warehouse, including dates after t. MS3 will refit topics using only data up to t (rolling refit) or assign new posts with `transform()` on a frozen model.

## Experiment 3: Hacker News AI/ML filter (to run)

**Question.** HN stories are kept only if they are about AI/ML (see [src/data-collector/README.md](../src/data-collector/README.md#hacker-news-collection-logic)). How much does each rule add, and where should the semantic threshold be?

**Method.** `just eval-hn-sample` pulls *all* stories with ≥ 10 points for 3 days (kept and rejected), applies the four rules and writes 200 random stories to `docs/hn_filter_sample.csv`. Two team members label each story 1 (AI/ML) or 0; disagreements are resolved together. `just eval-hn-score` then reports precision, recall and F1 for:

| filter | precision | recall | F1 |
|---|---|---|---|
| domain + arXiv category + keyword | – | – | – |
| + semantic ≥ 0.40 | – | – | – |
| + semantic ≥ 0.45 (current) | – | – | – |
| + semantic ≥ 0.50 | – | – | – |

**Decision.** Set `semantic_threshold` in `configs/pipeline.yaml` to the best F1, and add frequently missed names to `ai_terms`.

## Experiment 4: global sequence model (LSTM) vs baselines (to run)

**Question.** Does a sequence model that reads each topic's last 28 days beat hand-made features (rule_score, logreg)?

**Method.** `lstm` scorer in `src/trend-scoring`: one LSTM shared by all topics, same label, 60/40 time split (with a 7-day embargo) and precision@5 as the other scorers; fixed default hyperparameters, no tuning yet. Results are written to `backtest.json` and `data/experiments/trends.jsonl` on every run.

| scorer | precision@5 |
|---|---|
| popularity / engagement / wow_growth / ma_zscore | – |
| rule_score | – |
| logreg | – |
| lstm | – |

**Expectation.** With HN alone the series are sparse (~1–3 posts per topic per day), so the LSTM may not beat logreg yet; it is meant to be re-evaluated once arXiv / Kaggle / Hugging Face data is in. Hyperparameters (lookback, hidden size, epochs) will then be tuned with time-series cross-validation.

## Next iteration (MS3)

1. Daily real collection (HN now; arXiv, Meta Kaggle, Hugging Face and Google Trends as their collectors land) for 3–4 weeks, then rerun both experiments on real data and report coherence (c_v) plus a small human evaluation of topic labels.
2. Topic tracking over time: `topics_over_time` or a frozen model with `transform()` to remove the leakage above. Merge and split detection.
3. Prediction model: gradient-boosted trees vs logistic regression. Add multivariate features (co-rising neighbor topics, linked-paper velocity). Report precision@K, recall and lead time, as defined in MS1.
4. LLM topic labels and evidence-grounded explanations (Gemini), deployed on Cloud Run.
5. Swap the in-memory watchlist for persistent storage; replace the research-area filter with an embedding classifier.
