import os
from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | None = None) -> dict[str, Any]:
    """Load configs/pipeline.yaml (or $PIPELINE_CONFIG)."""
    path = path or os.environ.get("PIPELINE_CONFIG", "/app/configs/pipeline.yaml")
    p = Path(path)
    if not p.exists():  # running outside docker from repo root
        p = Path(__file__).resolve().parents[4] / "configs" / "pipeline.yaml"
    with open(p) as f:
        return yaml.safe_load(f)
