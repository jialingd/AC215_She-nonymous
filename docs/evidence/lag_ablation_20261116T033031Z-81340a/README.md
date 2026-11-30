# Evidence: count lag 7 / 14 / 30 days (Experiment 5, MS5)

Raw outputs of the twelve `trends` backtests behind
[docs/experiments.md, Experiment 5](../../experiments.md#experiment-5-ms5-count-lag-7--14--30-days).

- **Data:** topic snapshot `20261116T033031Z-81340a` (the one served since 2026-11-16) and the warehouse from the
  bucket, 297,037 posts with a topic, 416 topics, 1,115 as-of dates; test period 2025-07-22 → 2026-10-10,
  base rate 0.200.
- **Runs:** count lag L = 30 / 14 / 7 days (`TRENDS_COUNT_LAG_DAYS`, engagement of the last 30 − L days hidden from
  every model), each with LSTM seed 42 (the configured seed), 1 and 2 (`trends.sequence_model.seed`), plus each lag
  once more with `TRENDS_LOGREG_EMBARGO=1` (`*_logreg_embargo.*`). It is a feature ablation on one fixed snapshot,
  not a replay of production at a 7-day lag (limits in Experiment 5). Code at
  commit `cd5bfa5`, run on 2026-11-30 on a laptop without the bucket (`DATA_ROOT` = a local copy, W&B off), so
  nothing was written to the shared store.
- **Reproduce:** `just lag-ablation 20261116T033031Z-81340a` (seed 42), or the local command in Experiment 5.

| file | content |
|---|---|
| `backtest_lag<L>_seed<S>.json` | the stage's `backtest.json`: precision@5 of every scorer, split dates, logreg coefficients, LSTM loss per epoch, `count_lag_days`, `engagement_unsettled_days` |
| `trends_lag<L>_seed<S>.log` | the stage's log for that run |
| `backtest_lag<L>_seed42_logreg_embargo.json`, `trends_lag<L>_seed42_logreg_embargo.log` | the same with the logreg embargo on |
| `summary.csv` | one row per run (12): precision@5 of every scorer, base rate, split, `logreg_embargo` |

LSTM precision@5, mean ± sd over the three seeds: lag 30 **0.705 ± 0.014**, lag 14 0.700 ± 0.022,
lag 7 **0.709 ± 0.014**. logreg (no seed dependence): 0.583 / 0.597 / 0.605; with the embargo 0.583 / 0.598 / 0.605.
