# data/

The local working copy (cache) of the shared GCS bucket `DATA_BUCKET`, with the same layout: every container
pulls what it reads from the bucket and pushes what it writes. Everything here is git-ignored except `kb/` and
this file. (Without `DATA_BUCKET`, this folder is the only data store.)

- `kb/raw/` is the **paper knowledge base** for RAG (NeurIPS / ICML / ICLR files imported manually by
  the team; format in [`src/rag-indexer/README.md`](../src/rag-indexer/README.md#paper-file-format)).
  It is committed to git. **Put your paper files here.**
- Every other folder is a pipeline stage output, versioned by snapshot ID (see
  [`docs/data_versioning.md`](../docs/data_versioning.md)):

| Folder | Written by | Content |
|---|---|---|
| `raw/<sid>/` | ingestion | one `<source>.jsonl` per source that returned data + `manifest.json` |
| `processed/<sid>/` | preprocessing | `posts.parquet`, `rejected.parquet` |
| `warehouse/posts.parquet` | preprocessing | all clean documents of every snapshot (what the models read) |
| `topics/<sid>/` | topic_model | topic assignments, keywords, embeddings |
| `trends/<sid>/` | trends | `topic_daily.parquet`, `trends.json` (LSTM ranking), `backtest.json` |
| `rag/<sid>/` | rag | normalized papers, chunks, retrieval examples |
| `experiments/` | topic_model, trends | append-only experiment logs (`*.jsonl`) |
| `state/` | ingestion | `hackernews_days.json`, `arxiv_days.json`: the days already collected per source (incremental runs) |
| `external/` | the team, once | external datasets imported as-is, never changed: `arxiv/history_v1/` (arXiv history CSVs, `just import-arxiv`) |
| `chroma_server/` | chromadb | the vector DB files |
| `logs/` | every stage | one log file per stage |

`just reset-data` deletes all generated folders (keeps `kb/`), so the next `just pipeline` re-collects
everything.
