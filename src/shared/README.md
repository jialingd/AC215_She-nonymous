# src/shared: the shared library `rp_common`

Small package installed into every Python container. Each Dockerfile copies the whole `src/shared/`
folder into the image (`COPY src/shared /app/src/shared`) before `uv sync`, and each service's
`pyproject.toml` depends on it as `rp-common = { path = "../shared", editable = true }`. Keeping these
pieces in one place means every stage versions data, logs and embeds text in exactly the same way.

```
src/shared/
├── pyproject.toml        # package rp-common
└── rp_common/            # import rp_common
    ├── versioning.py
    ├── embeddings.py
    ├── logging_utils.py
    └── config.py
```

| Module | What it provides |
|---|---|
| `versioning.py` | `new_snapshot_id()` (`<UTC timestamp>-<6 hex>`), `stage_dir()`, `set_latest()` / `resolve_snapshot()` (the `LATEST` pointer or `SNAPSHOT_ID`), `file_sha256()`, the `Manifest` dataclass (`add_file`, `add_parent`), `write_manifest()` / `read_manifest()` |
| `embeddings.py` | `Embedder`: `fastembed` (ONNX MiniLM, cached in `$FASTEMBED_CACHE_PATH`) or `tfidf` (TF-IDF + SVD, `fit` / `save` / `load`); lazy imports so containers only install what they use |
| `logging_utils.py` | `get_logger(stage)`: `timestamp [stage] LEVEL message` to stdout (visible in `docker compose logs`) and to `$LOG_DIR/<stage>.log` (evidence files) |
| `config.py` | `load_config()`: reads `configs/pipeline.yaml` (`$PIPELINE_CONFIG`), with a fallback for running from the repo |

## The manifest contract

Every stage writes `data/<stage>/<sid>/manifest.json`:

```json
{
  "snapshot_id": "20261013T191658Z-eb705d",
  "stage": "processed",
  "params": {"...": "config used"},
  "parents": [{"stage": "raw", "snapshot_id": "...", "files": {"hackernews.jsonl": "<sha256>"}}],
  "files": [{"name": "posts.parquet", "sha256": "...", "rows": 3257}],
  "metrics": {"...": "..."},
  "code_version": {"image_version": "0.2.0", "git_commit": "a1b2c3d"}
}
```

See [`docs/data_versioning.md`](../../docs/data_versioning.md).
