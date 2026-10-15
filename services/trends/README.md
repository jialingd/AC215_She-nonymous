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
cross-platform flag (e.g. a topic rising on arXiv *and* HN / Hugging Face) · share of all posts.

Google Trends interest (`processed/<sid>/google_trends.parquet`) is produced by preprocessing and is the
next feature to add (search interest for keywords matching a topic), once the collector is in.

## Scorers compared

| Scorer | Description |
|---|---|
| `popularity` | 7-day volume (MS1 baseline 1) |
| `wow_growth` | week-over-week growth (MS1 baseline 2) |
| `ma_zscore` | moving-average z-score (MS1 baseline 3) |
| `rule_score` | z(growth) + 0.5·z(accel) + 0.7·z(author growth) + 0.3·z(communities) + 0.3·cross-platform − 0.5·[already top 20% by share] |
| `logreg` | logistic regression on all features, trained on the first 60% of as-of dates |

**Label:** a topic is "emerging at t" if its next-7-day volume is ≥ 1.3× the last 7 days (with a minimum post count).
**Metric:** precision@5 over the held-out later dates. Results and caveats (including the topic-fit
leakage that will be fixed in MS3): [`docs/experiments.md`](../../docs/experiments.md).

## Output (`data/trends/<sid>/`)

| File | Content |
|---|---|
| `topic_daily.parquet` | topic × day: posts, engagement, unique authors, communities, counts per platform (`hn`, `arxiv`, `kaggle`, `hf`) |
| `trends.json` | ranked topics at the latest date: features, scores, confidence, 28-day sparkline (dashboard screen 1) |
| `backtest.json` | as-of dates, train/test split, precision@5 per scorer, logreg coefficients |
| `manifest.json` | params, metrics, model version `trends-baseline-v0.2`, lineage |

Each run also appends to `data/experiments/trends.jsonl`.

## Code map (`src/trends/main.py`)

`daily_table()` → `features_at()` → `rule_score()` / logreg → `future_label()` → `precision_at_k()` →
`backtest()` → `main()`.

## Tests (`tests/`, run inside this container)

`test_trend_label_and_precision`: a topic whose volume triples is labelled emerging, a flat one is not, and
precision@1 of a correct ranking is 1.0.

```bash
docker compose run --rm --no-deps trends uv run --no-sync --with pytest pytest -q tests
```

## Run

```bash
docker compose run --rm trends
SNAPSHOT_ID=<sid> docker compose run --rm trends
```
