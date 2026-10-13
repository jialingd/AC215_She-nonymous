import logging
import os
import sys


def get_logger(stage: str) -> logging.Logger:
    """Logger that prints `timestamp [stage] LEVEL message` to stdout.

    Docker captures stdout, so `docker compose logs <service>` shows these lines.
    If LOG_DIR is set, logs are also appended to $LOG_DIR/<stage>.log so runs leave
    evidence files that can be committed under docs/evidence/.
    """
    logger = logging.getLogger(stage)
    if logger.handlers:
        return logger
    logger.setLevel(os.environ.get("LOG_LEVEL", "INFO"))
    fmt = logging.Formatter(f"%(asctime)s [{stage}] %(levelname)s %(message)s", "%Y-%m-%dT%H:%M:%S")
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(sh)
    log_dir = os.environ.get("LOG_DIR")
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.FileHandler(os.path.join(log_dir, f"{stage}.log"))
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    logger.propagate = False
    return logger
