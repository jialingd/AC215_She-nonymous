# Data and version tracking

## Snapshot manifests (built-in, always on)

Each pipeline run creates one **snapshot ID** (`<UTC timestamp>-<6 hex>`). Every stage writes to its own folder and records its lineage:

```
data/
├── raw/<sid>/{hackernews,arxiv,kaggle,huggingface,google_trends}.jsonl + manifest.json        ← ingestion
├── processed/<sid>/{posts,rejected,google_trends}.parquet + manifest   ← preprocessing
├── warehouse/posts.parquet                               ← cumulative, deduplicated across snapshots
├── topics/<sid>/{doc_topics.parquet,topics.json,embeddings.npy} + manifest
├── trends/<sid>/{topic_daily.parquet,trends.json,backtest.json} + manifest
├── rag/<sid>/{papers.parquet,chunks.parquet,retrieval_examples.json} + manifest  (+ ChromaDB collection)
├── kb/raw/    ← paper files for the RAG knowledge base (uploaded by the team, synced with GCS)
├── experiments/{topic_model,trends}.jsonl                ← append-only experiment log
└── <stage>/LATEST                                        ← newest snapshot id per stage
```

Example `manifest.json` (processed):

```json
{
  "snapshot_id": "20261013T182521Z-fe0185",
  "stage": "processed",
  "params": {"min_chars": 40, "english_only": true, "near_duplicate_threshold": 0.92, ...},
  "parents": [{"stage": "raw", "snapshot_id": "20261013T182521Z-fe0185",
               "files": {"hackernews.jsonl": "cf894d34…", "arxiv.jsonl": "093625c3…"}}],
  "files": [{"name": "posts.parquet", "sha256": "6250…", "bytes": 75769, "rows": 1022}, ...],
  "metrics": {"rows_in": 1490, "rows_out": 1022, "reject_reasons": {...}},
  "code_version": {"image_version": "0.2.0", "git_commit": "a1b2c3d"}
}
```

**Which data version does each container use?**

- `ingestion` creates a new `<sid>`, or uses `SNAPSHOT_ID` if it is set.
- Every later container reads `<upstream stage>/LATEST`, or `SNAPSHOT_ID` if it is set, and writes its outputs under the same `<sid>`. The `parents` field in its manifest records the exact upstream file hashes it consumed.

To reproduce a run:

```bash
SNAPSHOT_ID=20261013T182521Z-fe0185 docker compose run --rm topic_model
```

`GET /api/meta` shows the snapshot each stage is currently serving.

**Code version:**

- Images are tagged `researchpulse/<stage>:0.2.0`.
- `GIT_COMMIT` is injected by the Makefile and written into every manifest.
- Python dependencies are pinned by each container's `uv.lock`.
- Model versions (`topics-baseline-v0.2`, `trends-baseline-v0.2`) are stored in the manifests and in `trends.json`.

## Optional: DVC with a GCS remote (planned for MS3)

```bash
uv tool install "dvc[gs]"
dvc init
dvc remote add -d gcs gs://researchpulse-data/dvc
dvc add data/raw data/warehouse        # creates .dvc pointer files, commit those to git
dvc push
git tag data-$(cat data/raw/LATEST)
```
