"""LSTM hyperparameter tuning with a W&B sweep on a time-ordered train / validation / test split.

    just tune <snapshot_id> [count]        # = python -m trends.tune --snapshot-id <sid> --count 20

as-of dates (same as the backtest in main.py), in time order:

    |---------- train 60 % ----------|-- embargo --|--- validation 20 % ---|-- embargo --|--- test 20 % ---|

* Every sweep trial trains the LSTM on the train dates whose 7-day label window ends before the validation
  period (embargo) and is scored by precision@5 on the validation dates only (W&B metric val/precision_at_5).
* After the sweep, the best trial's hyperparameters AND the current defaults from configs/pipeline.yaml are each
  trained once on train + validation (embargoed before the test period) and evaluated ONCE on the test dates,
  so "tuned vs default" is an honest comparison. Results: W&B run "lstm-tuned-final" and
  experiments/lstm_tuning/<sid>/best.json (+ lstm_tuned.npz), pushed to the bucket.

The served trends/<sid>/ is not touched. To use the tuned values in the pipeline, copy best.json's "best_params"
into configs/pipeline.yaml (trends.sequence_model).
The data is loaded once; every trial is one W&B run in the same process (wandb.agent with a function).
"""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import pandas as pd

# search space: every key is a trends.sequence_model setting
SWEEP_PARAMETERS = {
    "epochs": {"values": [20, 40, 60]},
    "hidden": {"values": [16, 32, 64]},
    "learning_rate": {"distribution": "log_uniform_values", "min": 3e-4, "max": 3e-3},
    "lookback": {"values": [14, 28, 42]},
    "batch_size": {"values": [256, 512]},
}
TUNED_KEYS = tuple(SWEEP_PARAMETERS)


# --------------------------------------------------------------------------- pure helpers (unit-tested)
def time_split(dates, sw: int, fractions=(0.6, 0.2)) -> tuple[list, list, list]:
    """Train / validation / test as-of dates in time order. Training dates whose label window (t, t+sw] reaches
    the validation period are dropped (embargo); same for the last validation dates before the test period
    when the validation set is used for training in the final fit (see final_train_dates)."""
    dates = list(dates)
    n = len(dates)
    i_val, i_test = int(n * fractions[0]), int(n * (fractions[0] + fractions[1]))
    val_start, test_start = dates[i_val], dates[i_test]
    train = [d for d in dates[:i_val] if d + pd.Timedelta(days=sw) < val_start]
    val = dates[i_val:i_test]
    test = dates[i_test:]
    assert test_start == test[0]
    return train, val, test


def final_train_dates(train, val, test, sw: int) -> list:
    """Train + validation dates whose label window ends before the test period (embargo)."""
    return [d for d in list(train) + list(val) if d + pd.Timedelta(days=sw) < test[0]]


def mean_precision_at_k(scorer, dates, k: int) -> float:
    """Average over as-of dates of the share of the top-k scored topics that really grew (same label as main.py)."""
    s = scorer.scores(list(dates))
    out = []
    for d, g in s.groupby("asof"):
        i = scorer.day_pos[d]
        y = pd.Series(scorer.y[:, i], index=scorer.topics)
        top = g.sort_values("lstm", ascending=False).head(k)["topic_id"]
        out.append(float(y.reindex(top).fillna(0).mean()))
    return float(np.mean(out)) if out else float("nan")


def base_rate(scorer, dates) -> float:
    idx = [scorer.day_pos[d] for d in dates if d in scorer.day_pos]
    y = scorer.y[:, idx]
    return float(np.nanmean(y)) if y.size else float("nan")


def train_and_score(scorer, params: dict, fit_dates, eval_dates, k: int, on_epoch=None) -> dict:
    """Fit the shared LSTM with these hyperparameters on fit_dates, return precision@k on eval_dates."""
    scorer.cfg = {**scorer.cfg, **params}
    scorer.lookback = int(scorer.cfg.get("lookback", 28))
    info = scorer.fit(fit_dates, on_epoch=on_epoch)
    if scorer.model is None:
        return {"precision": float("nan"), "info": info}
    return {"precision": mean_precision_at_k(scorer, eval_dates, k), "info": info}


# --------------------------------------------------------------------------- run
def load_daily(snapshot_id: str):
    from rp_common import DATA_ROOT, remote
    from trends.main import daily_table

    remote.pull(*(f"topics/{snapshot_id}/{f}" for f in ("manifest.json", "doc_topics.parquet")),
                "warehouse/posts.parquet")
    posts = pd.read_parquet(DATA_ROOT / "warehouse" / "posts.parquet")
    dt = pd.read_parquet(DATA_ROOT / "topics" / snapshot_id / "doc_topics.parquet")
    return daily_table(posts.merge(dt, on="post_id", how="inner"))


def main() -> None:
    from rp_common import DATA_ROOT, get_logger, load_config, remote, resolve_snapshot
    from rp_common.cli import apply_cli_args
    from trends.sequence import SequenceScorer

    log = get_logger("tune")
    apply_cli_args()
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=20, help="number of sweep trials")
    ap.add_argument("--method", default="bayes", choices=["bayes", "random", "grid"])
    args, _ = ap.parse_known_args()

    try:
        from rp_common.secret_env import load_secret_env

        load_secret_env("WANDB_API_KEY", required=False)
    except Exception as e:  # noqa: BLE001
        log.warning("WANDB_API_KEY not readable from Secret Manager (%s)", e)
    if not os.environ.get("WANDB_API_KEY") and os.environ.get("WANDB_MODE") != "offline":
        raise SystemExit("tuning needs W&B: set WANDB_API_KEY in .env")
    import wandb

    from trends.main import apply_env_overrides

    full_cfg = load_config()  # same engagement mask (engagement_unsettled_days) as the served model
    cfg = apply_env_overrides(full_cfg["trends"], full_cfg.get("ingestion"))
    sw, k = cfg["short_window"], cfg["top_k"]
    default_params = {key: (cfg["sequence_model"] or {}).get(key) for key in TUNED_KEYS}
    remote.pull_latest("topics")
    snapshot_id = resolve_snapshot("topics")
    daily = load_daily(snapshot_id)
    first, last = daily["day"].min(), daily["day"].max()
    dates = pd.date_range(first + pd.Timedelta(days=sw + cfg["long_window"]), last - pd.Timedelta(days=sw),
                          freq="D", tz="UTC")
    train, val, test = time_split(dates, sw)
    scorer = SequenceScorer(daily, dict(cfg["sequence_model"] or {}), sw, cfg["growth_label_ratio"],
                            cfg["min_topic_posts"], eng_mask_days=cfg["engagement_unsettled_days"])
    split_info = {
        "train": [str(train[0].date()), str(train[-1].date()), len(train)],
        "val": [str(val[0].date()), str(val[-1].date()), len(val)],
        "test": [str(test[0].date()), str(test[-1].date()), len(test)],
        "base_rate_val": round(base_rate(scorer, val), 4), "base_rate_test": round(base_rate(scorer, test), 4),
    }
    log.info("snapshot %s, %d topics, split %s", snapshot_id, len(scorer.topics), json.dumps(split_info))

    project = os.environ.get("WANDB_PROJECT", "researchpulse")
    entity = os.environ.get("WANDB_ENTITY") or None
    common = {"snapshot_id": snapshot_id, "git_commit": os.environ.get("GIT_COMMIT", "unknown"), **split_info}
    trials: list[tuple[float, dict]] = []

    def trial() -> None:
        with wandb.init(group=f"tune-{snapshot_id}", job_type="lstm-tune", tags=["lstm-tune"]) as run:
            params = {key: run.config[key] for key in TUNED_KEYS}
            run.config.update(common, allow_val_change=True)
            run.define_metric("epoch")
            run.define_metric("train/*", step_metric="epoch")
            t0 = time.time()
            r = train_and_score(scorer, params, train, val, k,
                                on_epoch=lambda e, loss: run.log({"epoch": e, "train/loss": loss}))
            run.summary["val/precision_at_5"] = r["precision"]
            run.summary["fit_seconds"] = round(time.time() - t0, 1)
            run.summary["val/base_rate"] = split_info["base_rate_val"]
            trials.append((r["precision"], params))
            log.info("trial %s -> val precision@5 %.4f", params, r["precision"])

    sweep_id = wandb.sweep({"name": f"lstm-{snapshot_id}", "method": args.method,
                            "metric": {"name": "val/precision_at_5", "goal": "maximize"},
                            "parameters": SWEEP_PARAMETERS}, project=project, entity=entity)
    wandb.agent(sweep_id, function=trial, count=args.count, project=project, entity=entity)
    done = [t for t in trials if not np.isnan(t[0])]
    if not done:
        raise SystemExit("no successful trial")
    best_val, best = max(done, key=lambda t: t[0])

    # ---- final, evaluated ONCE on the test period: tuned vs current defaults, same training dates
    fit_dates = final_train_dates(train, val, test, sw)
    out_rel = f"experiments/lstm_tuning/{snapshot_id}"
    out_dir = DATA_ROOT / out_rel
    out_dir.mkdir(parents=True, exist_ok=True)
    with wandb.init(project=project, entity=entity, name="lstm-tuned-final", group=f"tune-{snapshot_id}",
                    job_type="lstm-final", tags=["lstm-tune", "final"],
                    config={**common, "sweep_id": sweep_id, "best_params": best, "default_params": default_params}) as run:
        run.define_metric("epoch")
        run.define_metric("final/*", step_metric="epoch")
        res_default = train_and_score(scorer, default_params, fit_dates, test, k)
        res_tuned = train_and_score(scorer, best, fit_dates, test, k,
                                    on_epoch=lambda e, loss: run.log({"epoch": e, "final/train_loss": loss}))
        if scorer.model is not None:
            scorer.model.save(out_dir / "lstm_tuned.npz", snapshot_id=snapshot_id, lookback=scorer.lookback,
                              input_platforms=list(scorer.platforms))
        result = {
            "snapshot_id": snapshot_id, "sweep_id": sweep_id, "n_trials": len(done), "split": split_info,
            "best_params": best, "best_val_precision_at_5": round(best_val, 4),
            "default_params": default_params,
            "test_precision_at_5": {"tuned": round(res_tuned["precision"], 4),
                                    "default": round(res_default["precision"], 4)},
        }
        run.summary.update({"test/precision_at_5_tuned": result["test_precision_at_5"]["tuned"],
                            "test/precision_at_5_default": result["test_precision_at_5"]["default"],
                            "val/best_precision_at_5": result["best_val_precision_at_5"],
                            "test/base_rate": split_info["base_rate_test"]})
        (out_dir / "best.json").write_text(json.dumps(result, indent=2))
        if (out_dir / "lstm_tuned.npz").exists():
            art = wandb.Artifact("trends-lstm-tuned", type="model", metadata=result)
            art.add_file(str(out_dir / "lstm_tuned.npz"))
            run.log_artifact(art)
    remote.push(out_rel)
    log.info("tuning done: %s", json.dumps(result))


if __name__ == "__main__":
    main()
