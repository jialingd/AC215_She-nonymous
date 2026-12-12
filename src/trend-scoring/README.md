# trends: emerging-trend model (LSTM)

Turns topics over time into a ranking of **emerging** topics (small now but about to grow). The ranking
model is a **global LSTM** shared by all topics; it is evaluated against simpler baselines with a
time-ordered backtest.

```
warehouse + topics/<sid>/doc_topics ──► topic × day table ──► LSTM windows (last 28 days) ──► P(grow)
                                                          └─► hand-made features ──► baselines
                                                                         │
                                  data/trends/<sid>/{topic_daily.parquet, trends.json, backtest.json}
```

## Label and metric

- **Label:** a topic is "emerging at as-of date t" if its next-7-day volume is ≥ 1.3× its last-7-day volume and
  at least `min_topic_posts` (5) posts.
- **Backtest:** every day with enough history before and 7 days after it is an as-of date; the first 60 % of as-of
  dates train the learned models, the remaining 40 % test every scorer.
- **Metric:** precision@5 over the test dates (share of the top-5 topics that really grew).

Volumes are **sample-weighted** (`sample_weight` from the HN popularity tiers), so sampled low-popularity
stories count 5× and weighted counts estimate the true number of posts.

## Primary model: global LSTM (`trends/sequence.py`)

Each topic alone is a short, sparse daily series, too little to train a sequence model on, so **one LSTM is
shared by all topics**: every (topic, as-of date) pair is a training window.

- **Input:** the last `lookback` (28) days of a topic: log volume, log engagement, log unique authors, share of
  the day's posts, log count per source (hn / arxiv / hf). Features are standardised on the training set.
- **Model:** LSTM (32 hidden units) → last hidden state → logistic output = P(topic grows ≥ 1.3× in the next 7 days).
  Loss: binary cross-entropy weighted for class imbalance; Adam (learning rate 0.001), 20 epochs, batch 256.
  Written in JAX + optax (CPU wheels from PyPI, no PyTorch).
- **Evaluation:** same label, same 60/40 time split and same precision@5 as the baselines, so it is directly
  comparable. Training dates stop 7 days before the test period (embargo) so no training label sees test data.
- **Ranking:** after the backtest it is refit on all labelled dates and scores every topic on the latest day.
  `trends.json` is sorted by this probability (`trend_score` = `confidence` = LSTM P(grow)).
- **Fallback:** if there are fewer than `min_train_sequences` (200) training windows, or only one label class,
  the LSTM is skipped, `backtest.json` says why, and the ranking falls back to `rule_score`
  (`trends.json → ranked_by: "rule_score"`).
- **Not tuned yet:** `lookback`, `hidden`, `epochs`, `learning_rate` are fixed defaults in `configs/pipeline.yaml`
  (`trends.sequence_model`).

## Baselines (compared in `backtest.json`)

| Scorer | Description |
|---|---|
| `popularity` | 7-day volume (MS1 baseline 1) |
| `wow_growth` | week-over-week growth (MS1 baseline 2) |
| `ma_zscore` | moving-average z-score: 7-day mean vs the prior 14 days (MS1 baseline 3) |
| `engagement` | 7-day points + comments |
| `rule_score` | z(growth) + 0.5·z(accel) + 0.7·z(author growth) + 0.4·z(engagement growth) + 0.3·z(communities) + 0.3·cross-platform − 0.5·[already top 20% by share] |
| `logreg` | logistic regression on the 10 hand-made features below, trained on the first 60 % of as-of dates |

Hand-made features (per topic, as of date t): 7-day volume (log) · week-over-week growth (log) · acceleration
(last 3 days vs previous 3) · moving-average z-score · unique-author growth · number of communities ·
cross-platform flag · share of all posts · 7-day engagement (log) · engagement growth.

**Engagement only once it is final (MS5).** Ingestion collects every day at T-7, when all counts are final, and
fetches the HN points / comments once more at T-30. The engagement of the last 30 − 7 = 23 days
(`engagement_unsettled_days`, derived from `ingestion.hackernews.window_end_days_ago` and
`engagement_refresh_days_ago`) is therefore still growing, and no model reads it: the two engagement features
use the last 7 days whose engagement is final (the 7 days ending at t − 23), and the LSTM's engagement input is
zero for the last 23 days of every window, in training, the backtest and the live ranking alike. Volume, authors,
share and the per-source counts still end at t. `trends.json` records `count_lag_days` and
`engagement_final_until`. `TRENDS_COUNT_LAG_DAYS=<L>` simulates another lag on the same data:
`just lag-ablation <sid>` runs L = 30 / 14 / 7 ([Experiment 5](../../docs/experiments.md#experiment-5-ms5-count-lag-7--14--30-days)).

Results and caveats: [`docs/experiments.md`](../../docs/experiments.md).

## Output (`data/trends/<sid>/`)

| File | Content |
|---|---|
| `topic_daily.parquet` | topic × day: posts, engagement, points, comments, unique authors, communities, counts per source (`hn`, `arxiv`, `hf`) |
| `trends.json` | `ranked_by` (`lstm` or `rule_score`) and the ranked topics at the latest date: `trend_score`, `confidence` (LSTM P(grow)), `rule_score`, `logreg_confidence`, volume, growth, authors, engagement, cross-platform flag, 28-day sparkline (dashboard screen 1) |
| `backtest.json` | `primary_model`, as-of dates, train/test split, precision@5 per scorer, logreg coefficients, LSTM training info (windows, loss per epoch) or why it was skipped |
| `manifest.json` | params, metrics, model version `trends-lstm-v0.5`, `ranked_by`, lineage |
| `hot.json` | discussion hot list (`trends/hot.py`, served by `GET /api/hot`): the hottest discussion topics of the last 7 days, at most 30, each with at least 3 counted posts (a single viral story is a post, not a topic). HN stories + Hugging Face articles are clustered on their own (k-means on the topic model's MiniLM embeddings), heat = sum of HN points percentiles of notable stories + 2 × sum of Hugging Face upvote percentiles, with a burst limit of 2 articles per author, day and topic for `hf/community`. A description of the present, not a forecast: no label, no model, no backtest; a failure only logs a WARNING and never stops the ranking or the gate. Settings: `pipeline.yaml` → `trends.hot`. |

Each run also appends to `data/experiments/trends.jsonl`.

## Code map

`trends/main.py`: `daily_table()` → `features_at()` → `rule_score()` / logreg → `future_label()` →
`precision_at_k()` → `backtest()` → `main()` (ranking by the LSTM).
`trends/sequence.py`: `topic_tensor()` → `future_labels()` → `windows()` → `LSTMClassifier` → `SequenceScorer`, `embargoed()`.

## Tests (`tests/`, run inside this container)

`test_trends.py`: a topic whose volume triples is labelled emerging, a flat one is not, and precision@1 of a
correct ranking is 1.0.
`test_sequence.py`: the LSTM labels equal `future_label`, window shapes / padding, the embargo, and a tiny training run.

```bash
docker compose run --rm --no-deps trends uv run --no-sync --with pytest pytest -q tests
```

## Run

```bash
docker compose run --rm trends
docker compose run --rm -e SNAPSHOT_ID=<sid> trends
```
