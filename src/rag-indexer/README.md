# rag: paper knowledge base → vector DB (LLM track)

Builds the retrieval index that grounds the app's *why is this topic rising?* explanations. The
index is built from **research papers**, not from the daily trend data:

| Knowledge-base source | How it gets here |
|---|---|
| Conference papers: NeurIPS, ICML, ICLR | imported manually (no crawler): the team commits paper files to **`data/kb/raw/`** in git (format below) |

Only the venues in `rag.venues` (NeurIPS, ICML, ICLR) are indexed. The arXiv papers collected by `ingestion` are a
trend signal only and are **not** indexed, so the index does not change with the nightly runs.

The daily Hacker News / arXiv / Hugging Face data is used to **detect** trends
(`topic_model`, `trends`). The papers are used to **explain** them.

```
data/kb/raw/*.jsonl|csv|json|parquet ─► normalize ─► keep venues ─► dedup ─► chunk (200 words, 40 overlap) ─► embed (fine-tuned MiniLM) ─► ChromaDB
                                                                                                                   └─► data/rag/<sid>/
```

## Where do the paper files go?

`src/rag-indexer/` holds only **code** (load, normalize, chunk, embed, index, retrieve). The paper
files are the **knowledge base**: a static, curated corpus that the team imports manually and
**commits to git** in `data/kb/raw/` (the only `data/` folder that is tracked):

```
data/kb/raw/                 ← put files here (any sub-folders, any of the 4 formats)
├── README.md
├── neurips_2024.jsonl
├── icml_2025.csv
└── iclr/2025.parquet
```

How to add the papers your teammates already scraped:

```bash
cp ~/Downloads/neurips_2024.jsonl data/kb/raw/
git add data/kb/raw/neurips_2024.jsonl && git commit -m "kb: NeurIPS 2024 papers" && git push
# locally, or on the VM after git pull:
docker compose up -d chromadb && docker compose run --rm --no-deps rag      # (re)build the index; or wait for the next `just pipeline`
```

Keep it to metadata + abstracts (no PDFs) and split large exports per conference and year:
GitHub warns above 50 MB per file and rejects files above 100 MB (the web upload limit is 25 MB).
Three conferences × one year of abstracts is roughly 10–20 MB.

With `DATA_BUCKET` set, `rag` also uploads these files to `kb/raw/` in the shared bucket and reads the bucket's
copy, so the bucket always holds the full knowledge base.

**Empty knowledge base.** If `data/kb/raw/` has no paper files and the warehouse has no arXiv papers, the
stage logs `knowledge base is empty`, writes a manifest without a collection and exits successfully, so the
API still starts. *Why is it rising* and the search page then answer that no papers are available yet.

## Paper file format

One paper per row (jsonl line / json list item / csv row / parquet row). Column names in brackets are accepted aliases.

| Field | Required | Example |
|---|---|---|
| `paper_id` [`id`, `arxiv_id`, `openreview_id`] | recommended (otherwise derived from the title) | `neurips2024-1234`, `2510.01234` |
| `title` | yes | `Scaling test-time compute…` |
| `abstract` [`summary`, `text`] | yes (≥ 40 characters) | |
| `authors` | no | `["A. Author", "B. Author"]` or `"A. Author; B. Author"` |
| `venue` [`conference`, `source`] | no; otherwise guessed from the file or folder name (`neurips`, `icml`, `iclr`, `arxiv`) | `NeurIPS` |
| `year` | no (taken from `published` if missing) | `2024` |
| `published` [`date`, `created_at`, `publication_date`] | no | `2024-12-10` |
| `url` [`link`, `pdf_url`, `abs_url`] | no | `https://openreview.net/forum?id=…` |

Example jsonl line:

```json
{"paper_id": "iclr2025-0042", "title": "…", "abstract": "…", "authors": ["…"], "venue": "ICLR", "year": 2025, "url": "https://openreview.net/forum?id=…"}
```

Duplicates are removed by `paper_id` and by normalized title. When a paper exists both as an arXiv
preprint and as a conference paper, the conference version is kept.

## Settings (`configs/pipeline.yaml → rag`)

| Key | Default | Meaning |
|---|---|---|
| `kb_dir` | `kb/raw` | path under `DATA_ROOT` (= `./data` in the repo) |
| `venues` | `[NeurIPS, ICML, ICLR]` | only papers from these venues are indexed; other rows in `kb/raw` are skipped |
| `embedding_backend`, `embedding_model` | fastembed, `models/embedding/20261023T064636Z-158194/onnx` | the fine-tuned MiniLM (MS5, see below); a hub name such as `sentence-transformers/all-MiniLM-L6-v2` (the encoder until MS4) also works; TF-IDF + SVD with `EMBEDDING_BACKEND=tfidf` |
| `chunk_words`, `chunk_overlap` | 200, 40 | an abstract is usually one chunk |
| `collection` | `researchpulse_papers` | ChromaDB collection; the model is appended (`collection_name()`): `researchpulse_papers_ft-<tuning sid>` for a fine-tuned export, `..._sentence-transformers_all-MiniLM-L6-v2` for the base model |
| `example_queries`, `top_k` | 2 queries, 5 | retrieval demo written on every run |

**Incremental rebuilds.** Each run computes a fingerprint of the KB files (SHA-256) and the settings
(including `venues`, the embedding model and, for a fine-tuned export, the sha256 of its `model.onnx`). If it
matches the previous run and the collection is complete, the collection is reused instead of re-embedding every paper.

**Fine-tuned encoder (MS5).** Since MS5 the index is built with the MiniLM that `src/embedding-tuner` fine-tuned on
this knowledge base (MS3, [Experiment 4](../../docs/experiments.md#experiment-4-ms3-fine-tuning-the-retrieval-encoder)),
exported to ONNX (`models/embedding/<sid>/onnx/`, `just export-embedding-onnx <sid>`). A model name starting with
`models/` is such an export: `rp_common.embeddings` opens it from `$FASTEMBED_CACHE_PATH/<path>` (the api image bakes
it in) or pulls it from the bucket into `DATA_ROOT`, and runs it through fastembed with the pooling the export
recorded (mean + normalize, as the base model; truncation 128 tokens, as trained). Index and query encoder switch
together: the collection name carries the model version, and the manifest records `embedding_backend`,
`embedding_model` (as actually used) and `embedding_model_sha256`, from which the api builds its query encoder
(`api.main.query_encoder`). `topic_model` and post search keep the base model (topic ids stay stable). Rebuilding the
index takes ~2-3 min of embedding on an M5 Pro laptop (41,631 chunks; the 128-token model is ~2x faster than the base
model at 256 tokens).

## Output

- ChromaDB collection (persisted by the `chromadb` container in `data/chroma_server`); chunk metadata:
  `post_id` (= paper id), `title`, `platform` (`conference` / `arxiv`), `community` (e.g. `ICLR 2025`),
  `venue`, `year`, `day`, `url`
- `data/rag/<sid>/papers.parquet`: the normalized knowledge base, one row per paper
- `data/rag/<sid>/chunks.parquet`, `retrieval_examples.json`, `embedder.joblib` (TF-IDF only)
- `manifest.json`: settings, every KB file with its SHA-256, paper counts per venue, fingerprint, `reused_from`;
  `params.embedding_model` / `embedding_model_sha256` / `collection_name` tell the api which encoder to query with
- `chroma/`: a file-based (embedded) copy of the collection, pushed with the snapshot. The api on Cloud Run has no
  Chroma server: it pulls `rag/<sid>/chroma/` from the bucket and opens it with `chromadb.PersistentClient`
  (`CHROMA_HOST` unset). docker-compose keeps using the Chroma server.

## Code map (`rag/main.py`)

`kb_files()` → `load_kb_files()` / `normalize_papers()` → `keep_venues()` → `dedup_papers()` →
`make_chunks()` / `chunk_text()` → `fingerprint()` → `chroma_client()` / `collection_name()` → `main()`.
At runtime `src/api-service` (`query_encoder()` / `retrieve()`) embeds the question with the model the manifest
names and queries the same collection.

## Tests (`tests/`, run inside this container)

`test_chunking_overlap` (word windows), `test_load_jsonl_and_csv_with_aliases`,
`test_rows_without_abstract_are_dropped`, `test_dedup_prefers_conference_version`,
`test_chunks_carry_paper_metadata`, `test_fingerprint_changes_with_content`.

```bash
docker compose run --rm --no-deps rag uv run --no-sync --with pytest pytest -q tests
```

## Run

```bash
docker compose up -d chromadb && docker compose run --rm --no-deps rag
docker compose run --rm -e SNAPSHOT_ID=<sid> --no-deps rag   # chromadb must be up
```
