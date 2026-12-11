"""The validation gate (trends/validation.py): which backtests may be served, and what happens to trends/LATEST."""
import json
import logging

import pytest

from trends.validation import DEFAULTS, evaluate, n_test_dates, run_gate, served_backtest

CFG = {"top_k": 5}  # no trends.validation block -> DEFAULTS


def backtest(lstm=0.70, logreg=0.60, base=0.20, primary="lstm", test_dates=("2025-08-13", "2026-11-16")):
    """A backtest.json like the one served on 2026-11-30 (LSTM 0.70, logreg 0.60, base rate 0.20)."""
    prec = {"popularity": 0.14, "engagement": 0.27, "wow_growth": 0.07, "rule_score": 0.08, "logreg": logreg}
    if primary == "lstm":
        prec["lstm"] = lstm
    return {"primary_model": primary, "positive_rate_test": base, "precision_at_5": prec,
            "test_dates": list(test_dates)}


def failed(result):
    return {c["check"] for c in result["checks"] if not c["passed"]}


def test_the_served_model_passes():
    r = evaluate(backtest(), CFG)
    assert r["passed"] and failed(r) == set()
    assert r["metric"] == "precision_at_5" and r["value"] == 0.70
    assert r["thresholds"] == DEFAULTS


@pytest.mark.parametrize("bt, check", [
    (backtest(lstm=0.55), "precision_at_5"),                    # below the absolute floor
    (backtest(lstm=0.61, logreg=0.60), "beats_baselines"),      # margin 0.01 < 0.02
    (backtest(lstm=0.62, base=0.40), "lift_over_base_rate"),    # 1.55x a random ranking
    (backtest(primary="rule_score"), "primary_model"),          # LSTM did not train -> fallback ranking
    (backtest(test_dates=("2026-11-01", "2026-11-16")), "min_test_dates"),  # 16 held-out days
])
def test_each_check_can_block(bt, check):
    r = evaluate(bt, CFG)
    assert not r["passed"] and check in failed(r)


def test_not_enough_history_fails_every_metric_check():
    r = evaluate({"n_asof_dates": 2, "note": "not enough history for backtest"}, CFG)
    assert not r["passed"]
    assert {"primary_model", "min_test_dates", "precision_at_5", "beats_baselines"} <= failed(r)


def test_regression_against_the_served_model():
    assert evaluate(backtest(lstm=0.68), CFG, served=backtest(lstm=0.70))["passed"]  # -0.02: within 0.05
    r = evaluate(backtest(lstm=0.64), CFG, served=backtest(lstm=0.72))              # -0.08
    assert not r["passed"] and failed(r) == {"no_regression"}


def test_thresholds_come_from_the_config():
    cfg = {"top_k": 5, "validation": {"min_precision": 0.75}}
    r = evaluate(backtest(lstm=0.70), cfg)
    assert failed(r) == {"precision_at_5"} and r["thresholds"]["min_precision"] == 0.75


def test_environment_overrides_one_run_and_are_recorded(monkeypatch):
    """Retrain's gate_override input (TRENDS_VALIDATION_<KEY>): the served model is rejected at min_precision=0.9."""
    monkeypatch.setenv("TRENDS_VALIDATION_MIN_PRECISION", "0.9")
    monkeypatch.setenv("TRENDS_VALIDATION_MIN_TEST_DATES", "500")
    r = evaluate(backtest(), CFG)
    assert not r["passed"] and failed(r) == {"precision_at_5", "min_test_dates"}
    assert r["thresholds"]["min_precision"] == 0.9 and r["thresholds"]["min_test_dates"] == 500
    assert r["overridden"] == ["min_test_dates", "min_precision"]
    monkeypatch.setenv("TRENDS_VALIDATION_ENABLED", "false")
    assert evaluate(backtest(), CFG)["passed"]


def test_no_override_by_default():
    assert evaluate(backtest(), CFG)["overridden"] == []


def test_disabled_gate_reports_but_never_blocks():
    r = evaluate(backtest(lstm=0.30), {"top_k": 5, "validation": {"enabled": False}})
    assert r["passed"] and not r["enabled"] and "precision_at_5" in failed(r)


def test_n_test_dates_counts_both_ends():
    assert n_test_dates({"test_dates": ["2026-01-01", "2026-01-31"]}) == 31
    assert n_test_dates({}) == 0


@pytest.mark.integration
def test_served_backtest_reads_trends_latest(tmp_path):
    (tmp_path / "trends" / "old").mkdir(parents=True)
    (tmp_path / "trends" / "LATEST").write_text("old\n")
    (tmp_path / "trends" / "old" / "backtest.json").write_text(json.dumps(backtest(lstm=0.71)))
    assert served_backtest("new", tmp_path) == ("old", backtest(lstm=0.71))
    assert served_backtest("old", tmp_path) == ("old", None)  # re-run of the served snapshot
    assert served_backtest("new", tmp_path / "empty") == (None, None)  # first run: nothing served yet


@pytest.mark.integration
def test_run_gate_writes_validation_json_and_logs_an_error_on_failure(tmp_path, caplog):
    out = tmp_path / "trends" / "new"
    out.mkdir(parents=True)
    log = logging.getLogger("test-validation")
    with caplog.at_level(logging.INFO, logger="test-validation"):
        r = run_gate("new", backtest(lstm=0.50), CFG, out, tmp_path, log)
    saved = json.loads((out / "validation.json").read_text())
    assert saved["passed"] is False and saved == r and saved["snapshot_id"] == "new"
    assert any(rec.levelno == logging.ERROR and "FAILED" in rec.getMessage() for rec in caplog.records)
