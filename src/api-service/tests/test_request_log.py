"""Monitoring (MS3): one structured log line per request, JSON on Cloud Run.

Unit tests of rp_common's JSON formatter and of the api's request middleware. The api logger does not propagate
to the root logger (so `docker compose logs` shows each line once), hence caplog cannot see it: the tests attach
their own handler to the "api" logger instead.
"""
import json
import logging

import pytest

import api.main as api_main
from rp_common.logging_utils import JsonFormatter, get_logger, json_logs_enabled


class Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records: list[logging.LogRecord] = []

    def emit(self, record):
        self.records.append(record)


@pytest.fixture
def captured():
    h = Capture()
    api_main.log.addHandler(h)
    yield h.records
    api_main.log.removeHandler(h)


# ---------------------------------------------------------------- formatter

def test_json_logs_are_on_on_cloud_run_and_off_locally(monkeypatch):
    monkeypatch.delenv("LOG_FORMAT", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)
    assert json_logs_enabled() is False
    monkeypatch.setenv("K_SERVICE", "researchpulse-api")  # Cloud Run sets this on every service / job
    assert json_logs_enabled() is True
    monkeypatch.setenv("LOG_FORMAT", "text")  # explicit setting wins
    assert json_logs_enabled() is False
    monkeypatch.delenv("K_SERVICE")
    monkeypatch.setenv("LOG_FORMAT", "json")
    assert json_logs_enabled() is True


def test_json_formatter_has_severity_message_and_extras():
    rec = logging.LogRecord("api", logging.WARNING, __file__, 1, "data is %s", ("stale",), None)
    rec.httpRequest = {"status": 503}
    rec.latency_ms = 12.5
    out = json.loads(JsonFormatter("api").format(rec))
    assert out["severity"] == "WARNING"
    assert out["message"] == "data is stale"
    assert out["stage"] == "api"
    assert out["httpRequest"] == {"status": 503} and out["latency_ms"] == 12.5
    assert "levelname" not in out and "args" not in out  # LogRecord internals are not leaked


def test_json_formatter_includes_the_traceback():
    try:
        raise ValueError("boom")
    except ValueError:
        import sys
        rec = logging.LogRecord("api", logging.ERROR, __file__, 1, "failed", None, sys.exc_info())
    out = json.loads(JsonFormatter("api").format(rec))
    assert out["severity"] == "ERROR" and "ValueError: boom" in out["exception"]


def test_get_logger_writes_one_json_object_per_line(monkeypatch, capsys):
    monkeypatch.setenv("LOG_FORMAT", "json")
    monkeypatch.delenv("LOG_DIR", raising=False)
    log = get_logger("test-json-stage")  # fresh name -> handlers configured now, under LOG_FORMAT=json
    log.info("hello %d", 1, extra={"path": "/x"})
    line = capsys.readouterr().out.strip().splitlines()[-1]
    out = json.loads(line)
    assert out == {**out, "severity": "INFO", "message": "hello 1", "stage": "test-json-stage", "path": "/x"}


# ---------------------------------------------------------------- middleware

def test_every_request_is_logged_with_status_and_latency(client, captured):
    assert client.get("/health").status_code == 200
    rec = [r for r in captured if getattr(r, "path", None) == "/health"][-1]
    assert rec.levelno == logging.INFO
    assert rec.httpRequest["requestMethod"] == "GET" and rec.httpRequest["status"] == 200
    assert rec.httpRequest["latency"].endswith("s") and rec.latency_ms >= 0
    assert "GET /health -> 200" in rec.getMessage()


def test_client_errors_are_warnings_and_server_errors_are_errors(empty_client, captured):
    assert empty_client.get("/api/topics/999999").status_code == 503  # no data yet -> 503 from latest()
    assert captured[-1].levelno == logging.ERROR and captured[-1].httpRequest["status"] == 503
    assert empty_client.get("/api/trends?limit=0").status_code == 422  # validation error -> 4xx
    assert captured[-1].levelno == logging.WARNING and captured[-1].httpRequest["status"] == 422


def test_trace_links_the_line_to_the_cloud_run_request_log(client, captured, monkeypatch):
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "proj-123")
    client.get("/health", headers={"X-Cloud-Trace-Context": "abcdef0123456789/1;o=1"})
    rec = captured[-1]
    assert getattr(rec, "logging.googleapis.com/trace") == "projects/proj-123/traces/abcdef0123456789"
