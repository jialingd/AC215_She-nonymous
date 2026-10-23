import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | None = None) -> dict[str, Any]:
    """Load configs/pipeline.yaml (or $PIPELINE_CONFIG)."""
    # One YAML shared by all containers (docker-compose mounts ./configs read-only at /app/configs). Stages copy
    # their config section into manifest params, so a config change shows up in the data lineage.
    path = path or os.environ.get("PIPELINE_CONFIG", "/app/configs/pipeline.yaml")
    p = Path(path)
    if not p.exists():  # running outside docker from repo root
        p = Path(__file__).resolve().parents[3] / "configs" / "pipeline.yaml"
    with open(p) as f:
        # safe_load: plain data only, no arbitrary Python objects constructed from the YAML.
        return yaml.safe_load(f)
