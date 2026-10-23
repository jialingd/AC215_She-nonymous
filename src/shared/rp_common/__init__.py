"""Shared utilities for ResearchPulse pipeline containers."""

from rp_common.logging_utils import get_logger
from rp_common.versioning import (
    DATA_ROOT,
    Manifest,
    file_sha256,
    new_snapshot_id,
    read_manifest,
    resolve_snapshot,
    set_latest,
    stage_dir,
    write_manifest,
)
# remote and embeddings are deliberately not re-exported: callers import them explicitly
# (`from rp_common import remote`, `from rp_common.embeddings import Embedder`), so importing rp_common alone
# needs only pyyaml / google-cloud-storage from its pyproject (embeddings needs numpy, not a dependency here).
from rp_common.config import load_config

__all__ = [
    "DATA_ROOT",
    "Manifest",
    "file_sha256",
    "get_logger",
    "load_config",
    "new_snapshot_id",
    "read_manifest",
    "resolve_snapshot",
    "set_latest",
    "stage_dir",
    "write_manifest",
]
