# scripts/arxiv/: how the arXiv history was made

One-off scripts (stdlib only, Python 3.9+) that produced the arXiv history the pipeline imports with
`just import-arxiv`. The nightly collection uses the same rules in
[`src/data-collector/ingestion/sources/arxiv.py`](../../src/data-collector/ingestion/sources/arxiv.py),
which is the version to change; these scripts are kept so the history can be reproduced.

| Script | Output | Notes |
|---|---|---|
| `download_arxiv_history.py` | `arxiv_ai_lg_2023-09-01_2026-09-01.csv` | arXiv API, one query per day, every paper whose categories include cs.AI or cs.LG (cross-lists count), by the UTC day of its first version. 9 columns: `arxiv_id, title, abstract, authors_json, published, updated, primary_category, categories_json, retrieved_at`. Resumable. |
| `enrich_arxiv_citations.py` | `…_with_citations.csv` | Semantic Scholar batch API (`S2_API_KEY`): adds `Citations, Influential_Citations, References, S2_Paper_ID, Citation_Status, Metrics_Retrieved_At`. Resumable (`--resume-by-id`). |

## The history dataset `history_v1`

```bash
python3 download_arxiv_history.py                    # defaults: 2023-09-01 .. 2026-09-01, cs.AI OR cs.LG
python3 enrich_arxiv_citations.py --input arxiv_ai_lg_2023-09-01_2026-09-01.csv
```

- 213,374 papers, first submitted 2023-09-01 … 2026-09-01, retrieved 2026-10-16/17. Metadata (e.g. `updated`)
  is as of retrieval, not as known at publication.
- Stored in `data/external/arxiv/history_v1/` (git-ignored) and the shared bucket
  `<DATA_BUCKET>/external/arxiv/history_v1/`, with a `SHA256SUMS` file. Never changed after upload: a
  re-download or a citation refresh goes to `history_v2/` or a new file name.
- **Pipeline input = `…_with_citations.csv`** (213,374 rows, same papers and columns as the plain CSV plus the 6
  citation columns; the plain CSV also works). `just import-arxiv` imports it as one raw snapshot **without the
  citation columns** (listed as `ignored_columns` in the manifest) and marks
  2023-09-01 … 2026-09-01 done in `state/arxiv_days.json`; the nightly collector continues from 2026-09-02 with the
  same 7-day lag as Hacker News (30 days until MS4).
- **Citation counts are NOT trend features.** They were retrieved in October 2026, so for any earlier backtest
  date they are future information. Use them only for after-the-fact evaluation (e.g. did the topics flagged
  early get more cited papers?) or display.

## Upload to the bucket (needs Storage Object Admin on the bucket)

```bash
cd <folder with the CSVs>
shasum -a 256 arxiv_ai_lg_2023-09-01_2026-09-01_with_citations.csv > SHA256SUMS
gcloud storage cp arxiv_ai_lg_2023-09-01_2026-09-01_with_citations.csv SHA256SUMS \
  gs://unique-voice-511517-b8-researchpulse-data/data/external/arxiv/history_v1/
just import-arxiv      # in the repo, on the machine that runs the pipeline
```
