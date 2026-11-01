"""Experiment tracking: Weights & Biases when a key is set, otherwise a no-op.

The existing experiments/*.jsonl logs are ALWAYS written by the stages (unchanged); W&B is an extra view on
top of them. So a run without WANDB_API_KEY behaves exactly like MS2.

    from rp_common.tracking import Tracker

    tr = Tracker("trends", snapshot_id, config=cfg)       # one W&B run per stage per snapshot
    tr.log({"lstm/loss": 0.61, "epoch": 3})
    tr.summary({"precision_at_5/lstm": 0.4})
    tr.artifact(out_dir / "lstm.npz", name="lstm", type="model")
    tr.finish()

Environment:
    WANDB_API_KEY   enables W&B (empty / missing -> no-op). On Vertex AI the key is not in the job spec:
                    WANDB_API_KEY_SECRET=projects/<p>/secrets/wandb-api-key/versions/latest is read from
                    Secret Manager with the job's identity (rp_common/secret_env.py), like AUTHOR_HASH_SALT.
    WANDB_PROJECT   default "researchpulse"
    WANDB_ENTITY    team / user (optional)
    WANDB_RUN_NAME  optional run name, e.g. "logreg-embargo" for an experiment
    WANDB_TAGS      optional comma-separated tags, e.g. "ms3,ablation"
    WANDB_MODE      "offline" to log locally only (W&B's own variable)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from rp_common.logging_utils import get_logger

log = get_logger("tracking")


def wandb_enabled() -> bool:
    return bool(os.environ.get("WANDB_API_KEY", "").strip()) or os.environ.get("WANDB_MODE") == "offline"


class Tracker:
    def __init__(self, stage: str, snapshot_id: str, config: dict[str, Any] | None = None):
        self.run = None
        try:
            from rp_common.secret_env import load_secret_env

            load_secret_env("WANDB_API_KEY", required=False)
        except Exception as e:  # missing secret / no permission: run without W&B, never fail the stage
            log.warning("WANDB_API_KEY not readable from Secret Manager (%s)", e)
        if not wandb_enabled():
            log.info("WANDB_API_KEY not set -> W&B off (experiments/*.jsonl only)")
            return
        try:
            import wandb
        except ImportError:
            log.warning("wandb not installed -> W&B off")
            return
        tags = [t.strip() for t in os.environ.get("WANDB_TAGS", "").split(",") if t.strip()]
        try:
            self.run = wandb.init(
                project=os.environ.get("WANDB_PROJECT", "researchpulse"),
                entity=os.environ.get("WANDB_ENTITY") or None,
                name=os.environ.get("WANDB_RUN_NAME") or f"{stage}-{snapshot_id}",
                group=snapshot_id,          # all stages of one pipeline run side by side in the UI
                job_type=stage,
                tags=[stage, *tags],
                config={**(config or {}), "snapshot_id": snapshot_id, "stage": stage,
                        "image_version": os.environ.get("IMAGE_VERSION", "dev"),
                        "git_commit": os.environ.get("GIT_COMMIT", "unknown")},
                reinit=True,
            )
            log.info("W&B run: %s", self.run.url)
        except Exception as e:  # a tracking outage must never fail the pipeline
            log.warning("W&B init failed (%s) -> W&B off", e)
            self.run = None

    @property
    def active(self) -> bool:
        return self.run is not None

    @property
    def url(self) -> str | None:
        return self.run.url if self.run else None

    def define_step(self, metric_glob: str, step_metric: str) -> None:
        """e.g. define_step("lstm/*", "epoch") -> loss curves are plotted against the epoch."""
        if self.run:
            self.run.define_metric(step_metric)
            self.run.define_metric(metric_glob, step_metric=step_metric)

    def log(self, data: dict[str, Any]) -> None:
        if self.run:
            self.run.log(data)

    def summary(self, data: dict[str, Any]) -> None:
        if self.run:
            for k, v in data.items():
                self.run.summary[k] = v

    def table(self, key: str, rows: list[dict[str, Any]]) -> None:
        if self.run and rows:
            import wandb

            cols = list(rows[0].keys())
            self.run.log({key: wandb.Table(columns=cols, data=[[r.get(c) for c in cols] for r in rows])})

    def artifact(self, path: Path, name: str, type: str, metadata: dict[str, Any] | None = None) -> None:
        if self.run:
            import wandb

            art = wandb.Artifact(name=name, type=type, metadata=metadata or {})
            art.add_file(str(path))
            self.run.log_artifact(art, aliases=["latest", str(self.run.config.get("snapshot_id"))])

    def finish(self) -> None:
        if self.run:
            self.run.finish()
            self.run = None
