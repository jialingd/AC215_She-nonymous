# src/shared/rp_common: shared library

Small package installed into every Python container (each Dockerfile copies `src/shared/rp_common` into the
image before `uv sync`). Keeping these pieces in one place means every stage versions data,
logs and embeds text in exactly the same way.

| Module | What it provides |
|---|---|
| `versioning.py` | `new_snapshot_id()` (`<UTC timestamp>-<6 hex>`), `stage_dir()`, `set_latest()` / `resolve_snapshot()` (the `LATEST` pointer or `SNAPSHOT_ID`), `file_sha256()`, the `Manifest` dataclass (`add_file`, `add_parent`), `write_manifest()` / `read_manifest()` |
| `embeddings.py` | `Embedder`: `fastembed` (ONNX MiniLM, cached in `$FASTEMBED_CACHE_PATH`) or `tfidf` (TF-IDF + SVD fallback, `fit` / `save` / `load`); lazy imports so containers only install what they use |
| `logging_utils.py` | `get_logger(stage)`: `timestamp [stage] LEVEL message` to stdout (visible in `docker compose logs`) and to `$LOG_DIR/<stage>.log` (evidence files) |
| `config.py` | `load_config()`: reads `configs/pipeline.yaml` (`$PIPELINE_CONFIG`), with a fallback for running from the repo |

## The manifest contract

Every stage writes `data/<stage>/<sid>/manifest.json`:

```json
{
  "snapshot_id": "20261013T182521Z-fe0185",
  "stage": "processed",
  "params": {"...": "config used"},
  "parents": [{"stage": "raw", "snapshot_id": "...", "files": {"hackernews.jsonl": "<sha256>"}}],
  "files": [{"name": "posts.parquet", "sha256": "...", "rows": 1022}],
  "metrics": {"...": "..."},
  "code_version": {"image_version": "0.2.0", "git_commit": "a1b2c3d"}
}
```

See [`docs/data_versioning.md`](../../../docs/data_versioning.md).
