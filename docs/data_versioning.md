# Data and version tracking

## Snapshot manifests (built-in, always on)

Each pipeline run creates one **snapshot ID** (`<UTC timestamp>-<6 hex>`). Every stage writes to its own folder and records its lineage.
The layout is the same in the shared GCS bucket (`DATA_BUCKET`, e.g. `gs://<project>-researchpulse-data/data/`) and in
each container's local working copy `./data` (a cache: every stage pulls what it reads from the bucket and pushes what it
writes, see `src/shared/rp_common/remote.py`):

```
<DATA_BUCKET>/   (= data/ locally)
├── raw/<sid>/{hackernews,arxiv,huggingface,hf_articles}.jsonl + manifest.json                 ← ingestion
├── processed/<sid>/{posts,rejected}.parquet + manifest                           ← preprocessing
├── warehouse/posts.parquet               ← cumulative, deduplicated across snapshots
├── topics/<sid>/{doc_topics.parquet,topics.json,embeddings.npy} + manifest
├── trends/<sid>/{topic_daily.parquet,trends.json,backtest.json,hot.json,hot_model.npz} + manifest       ← LSTM ranking + backtest
├── fresh/<id>/{posts.jsonl,embeddings.npy} + manifest    ← last 8 days of HN + HF articles with today's points (end of each ingestion run)
├── hot/<id>/hot.json + manifest          ← the daily "Hot right now" list (trends.hot_fresh on fresh/LATEST + trends/<sid>/hot_model.npz)
├── rag/<sid>/{papers.parquet,chunks.parquet,retrieval_examples.json} + manifest (+ ChromaDB collection)
├── kb/raw/                               ← paper files for the RAG knowledge base (committed to git, copied to the bucket by rag)
├── state/{hackernews,arxiv}_days.json    ← days already collected per source (incremental nightly runs)
├── external/arxiv/history_v1/            ← arXiv history CSVs, imported once (`just import-arxiv`); never changed
├── experiments/{topic_model,trends}.jsonl   ← append-only experiment log
└── <stage>/LATEST                        ← newest snapshot id per stage
```

Example `manifest.json` (processed, from the 2026-10-13 VM run):

```json
{
  "snapshot_id": "20261013T191658Z-eb705d",
  "stage": "processed",
  "params": {"min_chars": 40, "english_only": true, "near_duplicate_threshold": 0.92, ...},
  "parents": [{"stage": "raw", "snapshot_id": "20261013T191658Z-eb705d",
               "files": {"hn.jsonl": "<sha256>"}}],
  "files": [{"name": "posts.parquet", "sha256": "…", "bytes": …, "rows": 3257}, ...],
  "metrics": {"rows_in": 3304, "rows_out": 3257,
              "reject_reasons": {"non_english": 21, "too_short": 17, "exact_duplicate_text": 8, "near_duplicate_text": 1}},
  "code_version": {"image_version": "0.2.0", "git_commit": "a1b2c3d"}
}
```

**Which data version does each container use?**

- `ingestion` creates a new `<sid>`, or uses `SNAPSHOT_ID` if it is set.
- Every later container reads `<upstream stage>/LATEST` from the bucket, or `SNAPSHOT_ID` if it is set, downloads that snapshot's files, and writes its outputs under the same `<sid>` back to the bucket. The `parents` field in its manifest records the exact upstream file hashes it consumed.

To reproduce a run:

```bash
docker compose run --rm -e SNAPSHOT_ID=20261013T191658Z-eb705d topic_model
```

`GET /api/meta` shows the snapshot each stage is currently serving.

**Code version:**

- Images are tagged `researchpulse/<stage>:0.2.0` (and `:<git sha>` in Artifact Registry).
- `GIT_COMMIT` is injected by the justfile and written into every manifest.
- Python dependencies are pinned by each container's `uv.lock`.
- Model versions (today `topics-baseline-v0.3`, `trends-lstm-v0.6`) are stored in the manifests and in `trends.json`
  (which also records `ranked_by`: `lstm`, or `rule_score` if the LSTM could not be trained yet).

Bucket objects are compared by MD5, so a stage only downloads files that changed since its cache was last filled.

## Optional: DVC with a GCS remote (planned for MS3)

```bash
uv tool install "dvc[gs]"
dvc init
dvc remote add -d gcs gs://researchpulse-data/dvc
dvc add data/raw data/warehouse        # creates .dvc pointer files, commit those to git
dvc push
git tag data-$(cat data/raw/LATEST)
```
