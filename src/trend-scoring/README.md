# trends: baseline emerging-trend model

Turns topics over time into a ranking of **emerging** topics (small now but growing) and evaluates
every scorer with a time-ordered backtest.

```
warehouse + topics/<sid>/doc_topics ──► topic × day table ──► features at date t ──► scores
                                                                        │
                       data/trends/<sid>/{topic_daily.parquet, trends.json, backtest.json}
```

## Features (per topic, as of date t)

7-day volume (log) · week-over-week growth (log) · acceleration (last 3 days vs previous 3) ·
moving-average z-score (7-day mean vs prior 14 days) · unique-author growth · number of communities ·
cross-platform flag (e.g. a topic rising on arXiv *and* HN / Hugging Face) · share of all posts ·
7-day engagement (points + comments, log) · engagement growth.

Volumes are **sample-weighted** (`sample_weight` from the HN popularity tiers), so sampled low-popularity
stories count 5× and weighted counts estimate the true number of posts.

Google Trends interest (`processed/<sid>/google_trends.parquet`) is produced by preprocessing and is the
next feature to add (search interest for keywords matching a topic), once the collector is in.

## Scorers compared

| Scorer | Description |
|---|---|
| `popularity` | 7-day volume (MS1 baseline 1) |
| `wow_growth` | week-over-week growth (MS1 baseline 2) |
| `ma_zscore` | moving-average z-score (MS1 baseline 3) |
| `engagement` | 7-day points + comments |
| `rule_score` | z(growth) + 0.5·z(accel) + 0.7·z(author growth) + 0.4·z(engagement growth) + 0.3·z(communities) + 0.3·cross-platform − 0.5·[already top 20% by share] |
| `logreg` | logistic regression on all features, trained on the first 60% of as-of dates |
| `lstm` | **global sequence model**: one LSTM shared by all topics, reads the last 28 days of each topic's daily series (see below) |

**Label:** a topic is "emerging at t" if its next-7-day volume is ≥ 1.3× the last 7 days (with a minimum post count).
**Metric:** precision@5 over the held-out later dates. Results and caveats (including the topic-fit
leakage that will be fixed in MS3): [`docs/experiments.md`](../../docs/experiments.md).

## Global sequence model (`src/trends/sequence.py`)

Each topic alone is a short, sparse daily series, too little to train a sequence model on, so **one LSTM is
shared by all topics**: every (topic, as-of date) pair is a training window.

- **Input:** the last `lookback` (28) days of a topic: log volume, log engagement, log unique authors, share of
  the day's posts, log count per platform (hn / arxiv / kaggle / hf). Features are standardised on the training set.
- **Model:** LSTM (32 hidden units) → last hidden state → logistic output = P(topic grows ≥ 1.3× in the next 7 days).
  Loss: binary cross-entropy weighted for class imbalance. Written in JAX + optax (CPU wheels from PyPI, no PyTorch).
- **Evaluation:** same label, same 60/40 time split and same precision@5 as every other scorer, so it is directly
  comparable. Training dates stop 7 days before the test period (embargo) so no training label sees test data.
  It is then refit on all labelled dates to give `seq_confidence` for the latest day in `trends.json`.
- **Not tuned:** `lookback`, `hidden`, `epochs`, `learning_rate` are fixed defaults in `configs/pipeline.yaml`
  (`trends.sequence_model`). With little history it is skipped and `backtest.json` says why.
- **Known limits:** topics are re-fit on the whole warehouse every night (the same topic-fit leakage as the other
  scorers, see `docs/experiments.md`), and topic ids are only stable within one run. It becomes worthwhile once
  arXiv / Kaggle / Hugging Face data is in and there are more windows per topic.

## Output (`data/trends/<sid>/`)

| File | Content |
|---|---|
| `topic_daily.parquet` | topic × day: posts, engagement, unique authors, communities, counts per platform (`hn`, `arxiv`, `kaggle`, `hf`) |
| `trends.json` | ranked topics at the latest date: features, scores, `confidence` (logreg), `seq_confidence` (LSTM), 28-day sparkline (dashboard screen 1) |
| `backtest.json` | as-of dates, train/test split, precision@5 per scorer, logreg coefficients, LSTM training info (windows, loss per epoch) |
| `manifest.json` | params, metrics, model version `trends-baseline-v0.4`, lineage |

Each run also appends to `data/experiments/trends.jsonl`.

## Code map (`src/trends/main.py`)

`daily_table()` → `features_at()` → `rule_score()` / logreg → `future_label()` → `precision_at_k()` →
`backtest()` → `main()`; `sequence.py`: `topic_tensor()` → `future_labels()` → `windows()` → `LSTMClassifier` → `SequenceScorer`.

## Tests (`tests/`, run inside this container)

`test_trend_label_and_precision`: a topic whose volume triples is labelled emerging, a flat one is not, and
precision@1 of a correct ranking is 1.0.
`test_sequence.py`: the LSTM labels equal `future_label`, window shapes / padding, the embargo, and a tiny training run.

```bash
docker compose run --rm --no-deps trends uv run --no-sync --with pytest pytest -q tests
```

## Run

```bash
docker compose run --rm trends
SNAPSHOT_ID=<sid> docker compose run --rm trends
```
