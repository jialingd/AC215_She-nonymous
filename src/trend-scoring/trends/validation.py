"""Validation gate (MS5): a newly trained ranking is served only if it is good enough.

The trends stage trains the LSTM, backtests it against the baselines on held-out dates (backtest.json) and writes
trends/<sid>/. This module decides whether trends/LATEST may move to <sid>; the api follows trends/LATEST within a
minute, so passing the gate IS the model deployment, and failing it keeps the model that is served now.

Checks (thresholds: configs/pipeline.yaml -> trends.validation; metric: precision@top_k on the test dates):

  primary_model         the LSTM trained (no fallback to the hand-made rule_score)
  min_test_dates        enough held-out as-of dates for the precision to mean something
  precision_at_k        absolute floor (base rate ~0.20, LSTM ~0.70, best baseline logreg ~0.60)
  lift_over_base_rate   precision / positive rate of the test dates (a random ranking has lift 1)
  beats_baselines       the LSTM beats every baseline in the same backtest by a margin
  no_regression         not much worse than the model that is served now (its own backtest.json)

Two ways to run it:
  * inside the trends stage (docker compose, `just run`): trends.main calls run_gate() before moving LATEST.
    A failed gate is an ERROR log line and LATEST stays; the stage still exits 0 so the local stack starts.
  * as its own step of the Vertex AI pipeline (`python -m trends.validation --snapshot-id <sid>`): the trends
    step runs with TRENDS_PROMOTE=0 (writes trends/<sid>/, leaves LATEST), this step evaluates and promotes.
    A failed gate exits 1, so the pipeline run (and the GitHub Actions retrain job) is marked failed.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

DEFAULTS = {
    "enabled": True,
    "require_primary": "lstm",
    "min_test_dates": 60,
    "min_precision": 0.60,
    "min_lift_over_base_rate": 2.0,
    "min_margin_over_baselines": 0.02,
    "max_regression": 0.05,
}


def settings(cfg: dict) -> dict:
    """trends.validation from pipeline.yaml on top of DEFAULTS, then TRENDS_VALIDATION_<KEY> environment overrides.

    The overrides are for one run only: the Retrain workflow's gate_override input (pipeline.py --gate-override), e.g.
    min_precision=0.9 to show that the gate rejects a model. They end up in validation.json ("thresholds",
    "overridden"), so a run with changed thresholds is never mistaken for a normal one."""
    v = {**DEFAULTS, **((cfg or {}).get("validation") or {})}
    for key, default in DEFAULTS.items():
        raw = os.environ.get(f"TRENDS_VALIDATION_{key.upper()}", "").strip()
        if not raw:
            continue
        if isinstance(default, bool):  # before int: bool is an int
            v[key] = raw.lower() in ("1", "true", "yes")
        elif isinstance(default, int):
            v[key] = int(float(raw))
        elif isinstance(default, float):
            v[key] = float(raw)
        else:
            v[key] = raw
    return v


def overridden_keys() -> list[str]:
    """The thresholds changed for this run through TRENDS_VALIDATION_<KEY> (see settings())."""
    return [k for k in DEFAULTS if os.environ.get(f"TRENDS_VALIDATION_{k.upper()}", "").strip()]


def n_test_dates(bt: dict) -> int:
    """Number of held-out as-of dates in a backtest.json (test_dates = [first, last], both included)."""
    try:
        first, last = (date.fromisoformat(d) for d in bt["test_dates"])
        return (last - first).days + 1
    except (KeyError, TypeError, ValueError):
        return 0


def _score(bt: dict | None, k: int) -> float | None:
    """precision@k of the backtest's primary model, or None."""
    if not bt:
        return None
    return (bt.get(f"precision_at_{k}") or {}).get(bt.get("primary_model"))


def evaluate(bt: dict, cfg: dict, served: dict | None = None) -> dict:
    """Run every check on one backtest.json. `served` = backtest.json of the model served now (None: no model yet).

    Returns {"passed", "enabled", "metric", "value", "checks": [{check, passed, value, threshold, note}],
    "thresholds"}. With enabled: false every check is still reported, but passed is always True."""
    v = settings(cfg)
    k = int((cfg or {}).get("top_k", 5))
    metric = f"precision_at_{k}"
    prec = bt.get(metric) or {}
    primary = bt.get("primary_model")
    score = prec.get(primary) if primary else None
    checks = []

    def check(name, ok, value, threshold, note=""):
        checks.append({"check": name, "passed": bool(ok), "value": value, "threshold": threshold, "note": note})

    check("primary_model", primary == v["require_primary"], primary, v["require_primary"],
          bt.get("note") or "the sequence model trained; no fallback to rule_score")
    n = n_test_dates(bt)
    check("min_test_dates", n >= v["min_test_dates"], n, v["min_test_dates"], "held-out as-of dates")
    check(metric, score is not None and score >= v["min_precision"], score, v["min_precision"],
          f"{primary} on the test dates")

    base = bt.get("positive_rate_test")
    lift = round(score / base, 3) if score is not None and base else None
    check("lift_over_base_rate", lift is not None and lift >= v["min_lift_over_base_rate"], lift,
          v["min_lift_over_base_rate"], f"positive rate of the test dates: {base}")

    baselines = {name: p for name, p in prec.items() if name != primary and p is not None}
    best = max(baselines, key=baselines.get) if baselines else None
    margin = round(score - baselines[best], 4) if score is not None and best else None
    check("beats_baselines", margin is not None and margin >= v["min_margin_over_baselines"], margin,
          v["min_margin_over_baselines"], f"best baseline: {best} {baselines.get(best)}" if best else "no baseline")

    served_score = _score(served, k)
    if served_score is None:
        check("no_regression", True, None, v["max_regression"], "no served model to compare with")
    else:
        drop = round(served_score - (score or 0.0), 4)
        check("no_regression", drop <= v["max_regression"], drop, v["max_regression"],
              f"served model: {served.get('primary_model')} {served_score} (drop = served - new)")

    enabled = bool(v["enabled"])
    return {
        "passed": all(c["passed"] for c in checks) if enabled else True,
        "enabled": enabled,
        "metric": metric,
        "value": score,
        "checks": checks,
        "thresholds": {key: v[key] for key in DEFAULTS},
        "overridden": overridden_keys(),
    }


def served_backtest(snapshot_id: str, data_root: Path, pull=None) -> tuple[str | None, dict | None]:
    """(snapshot id, backtest.json) of the ranking served now = trends/LATEST, read before LATEST moves.

    The bucket's pointer is read directly (not via pull_latest: a pinned SNAPSHOT_ID would skip it). A re-run of the
    same snapshot compares with nothing, because its backtest.json is the one just overwritten."""
    if pull is not None:
        try:
            pull("trends/LATEST")
        except Exception:  # noqa: BLE001 - no pointer yet (first run) or bucket unreachable
            pass
    p = Path(data_root) / "trends" / "LATEST"
    sid = p.read_text().strip() if p.exists() else ""
    if not sid or sid == snapshot_id:
        return (sid or None), None
    if pull is not None:
        try:
            pull(f"trends/{sid}/backtest.json")
        except Exception:  # noqa: BLE001
            pass
    f = Path(data_root) / "trends" / sid / "backtest.json"
    return sid, (json.loads(f.read_text()) if f.exists() else None)


def run_gate(snapshot_id: str, bt: dict, cfg: dict, out_dir: Path, data_root: Path, log, pull=None) -> dict:
    """Evaluate, write <out_dir>/validation.json, log one line per check. Does not move LATEST."""
    served_sid, served = served_backtest(snapshot_id, data_root, pull)
    result = evaluate(bt, cfg, served)
    result.update({"snapshot_id": snapshot_id, "served_snapshot_id": served_sid})
    (Path(out_dir) / "validation.json").write_text(json.dumps(result, indent=2))
    for c in result["checks"]:
        log.info("validation %-20s %s value=%s threshold=%s %s", c["check"], "PASS" if c["passed"] else "FAIL",
                 c["value"], c["threshold"], c["note"])
    if result["overridden"]:
        log.warning("validation thresholds overridden for this run: %s",
                    {k: result["thresholds"][k] for k in result["overridden"]})
    if result["passed"]:
        log.info("validation gate PASSED for %s (%s=%s)", snapshot_id, result["metric"], result["value"])
    else:
        failed = [c["check"] for c in result["checks"] if not c["passed"]]
        log.error("validation gate FAILED for %s (%s); trends/LATEST stays at %s", snapshot_id, ", ".join(failed),
                  served_sid)
    return result


def promote(snapshot_id: str, passed: bool, *extra: str) -> None:
    """Push trends/<sid>/ (+ extra paths); move and push trends/LATEST only if the gate passed."""
    from rp_common import remote, set_latest

    if passed:
        set_latest("trends", snapshot_id)
        remote.push(f"trends/{snapshot_id}", *extra, "trends/LATEST")
    else:  # kept in the bucket for inspection, never served
        remote.push(f"trends/{snapshot_id}", *extra)


def main() -> int:
    """Pipeline step: `python -m trends.validation --snapshot-id <sid>` after the trends step (TRENDS_PROMOTE=0)."""
    from rp_common import DATA_ROOT, get_logger, load_config, remote, resolve_snapshot
    from rp_common.cli import apply_cli_args

    log = get_logger("validation")
    apply_cli_args()
    cfg = load_config()["trends"]
    remote.pull_latest("topics")
    snapshot_id = resolve_snapshot("topics")  # same id as the trends step (pinned by the pipeline)
    remote.pull(f"trends/{snapshot_id}/backtest.json")
    bt_path = DATA_ROOT / "trends" / snapshot_id / "backtest.json"
    if not bt_path.exists():
        log.error("no trends/%s/backtest.json: did the trends step run?", snapshot_id)
        return 1
    result = run_gate(snapshot_id, json.loads(bt_path.read_text()), cfg, bt_path.parent, DATA_ROOT, log,
                      pull=remote.pull)
    promote(snapshot_id, result["passed"])
    if result["passed"]:
        log.info("trends/LATEST -> %s: the api serves the new ranking within a minute", snapshot_id)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
