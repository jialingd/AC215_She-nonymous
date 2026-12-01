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
    ├── remote.py         # the shared GCS data store
    ├── embeddings.py
    ├── logging_utils.py
    └── config.py
```

| Module | What it provides |
|---|---|
| `versioning.py` | `new_snapshot_id()` (`<UTC timestamp>-<6 hex>`), `stage_dir()`, `set_latest()` / `resolve_snapshot()` (the `LATEST` pointer or `SNAPSHOT_ID`), `file_sha256()`, the `Manifest` dataclass (`add_file`, `add_parent`), `write_manifest()` / `read_manifest()` |
| `remote.py` | the **shared GCS data store**: `pull(paths)` downloads objects from `DATA_BUCKET` into the local cache `$DATA_ROOT` (skipping files with the same MD5), `push(paths)` uploads outputs, `pull_latest(stage)` refreshes a `LATEST` pointer. No-ops when `DATA_BUCKET` is unset. Auth: Application Default Credentials, i.e. the key in `GOOGLE_APPLICATION_CREDENTIALS` (`/secrets/data-service-account.json`) or the VM's service account. `file://<folder>` stands in for the bucket in tests |
| `embeddings.py` | `Embedder`: `fastembed` (ONNX MiniLM, cached in `$FASTEMBED_CACHE_PATH`) or `tfidf` (TF-IDF + SVD, `fit` / `save` / `load`); a model name starting with `models/` (MS5) is our fine-tuned ONNX export, opened from `$FASTEMBED_CACHE_PATH/<path>` (baked into the api image) or pulled from the bucket, run by fastembed as a custom model (`tag` = `ft-<sid>` for collection names, `model_sha256()` to pin it); lazy imports so containers only install what they use |
| `logging_utils.py` | `get_logger(stage)`: `timestamp [stage] LEVEL message` to stdout (visible in `docker compose logs`) and to `$LOG_DIR/<stage>.log` (evidence files) |
| `config.py` | `load_config()`: reads `configs/pipeline.yaml` (`$PIPELINE_CONFIG`), with a fallback for running from the repo |

## The manifest contract

Every stage writes `<stage>/<sid>/manifest.json` (to the shared bucket and its local cache):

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
