import json
import logging
import os
import sys

# Attributes every LogRecord carries; anything else on the record came from `extra={...}` and is emitted as a
# JSON field (e.g. the api's request middleware passes extra={"httpRequest": {...}}).
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime", "taskName"}

# Python level -> Cloud Logging severity (https://cloud.google.com/logging/docs/reference/v2/rest/v2/LogEntry#LogSeverity)
_SEVERITY = {"DEBUG": "DEBUG", "INFO": "INFO", "WARNING": "WARNING", "ERROR": "ERROR", "CRITICAL": "CRITICAL"}


def json_logs_enabled() -> bool:
    """One JSON object per line instead of plain text?  LOG_FORMAT=json|text wins; otherwise on when running on
    Cloud Run (K_SERVICE is set there by the platform, for services and jobs), off locally / in docker compose."""
    fmt = os.environ.get("LOG_FORMAT", "").lower()
    if fmt in ("json", "text"):
        return fmt == "json"
    return bool(os.environ.get("K_SERVICE"))


class JsonFormatter(logging.Formatter):
    """Structured log line for Cloud Logging: Cloud Run parses a JSON line on stdout into `jsonPayload`, maps the
    `severity` key to the entry's severity and `httpRequest` to the entry's http fields, so Logs Explorer can
    filter on `severity>=ERROR` or `httpRequest.status>=500` instead of grepping text."""

    def __init__(self, stage: str):
        super().__init__()
        self.stage = stage

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "severity": _SEVERITY.get(record.levelname, "DEFAULT"),
            "message": record.getMessage(),
            "stage": self.stage,
            "logger": record.name,
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%S") + "Z",
        }
        for key, value in record.__dict__.items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                entry[key] = value
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry, default=str)


def get_logger(stage: str) -> logging.Logger:
    """Logger that prints `timestamp [stage] LEVEL message` to stdout (or one JSON object per line, see
    json_logs_enabled(): automatic on Cloud Run, LOG_FORMAT=json to force it locally).

    Docker captures stdout, so `docker compose logs <service>` shows these lines; on Cloud Run stdout goes to
    Cloud Logging. If LOG_DIR is set, logs are also appended to $LOG_DIR/<stage>.log so runs leave evidence
    files that can be committed under docs/evidence/.
    """
    logger = logging.getLogger(stage)
    # Already configured (get_logger called again for the same stage): do not add duplicate handlers.
    if logger.handlers:
        return logger
    logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    if json_logs_enabled():
        fmt: logging.Formatter = JsonFormatter(stage)
    else:
        fmt = logging.Formatter(f"%(asctime)s [{stage}] %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    # docker-compose sets LOG_DIR=/app/data/logs, i.e. inside the mounted ./data, so logs outlive the container.
    log_dir = os.environ.get("LOG_DIR")
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, f"{stage}.log"))
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    # Do not also pass records to the root logger, which would print every line twice.
    logger.propagate = False
    return logger
