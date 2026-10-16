# data/kb/raw/: paper knowledge base for RAG

Put the conference paper files here (NeurIPS / ICML / ICLR, and optionally extra arXiv exports).
They are imported manually (no crawler) and **committed to git**. The `rag` container indexes every
`.jsonl`, `.json`, `.csv` and `.parquet` file in this folder (sub-folders are fine; this README is ignored).

One paper per row. Required: `title`, `abstract`. Recommended: `paper_id`, `authors`, `venue`, `year`, `url`.
Full format and accepted column aliases: [src/rag-indexer/README.md](../../../src/rag-indexer/README.md#paper-file-format).

```json
{"paper_id": "iclr2025-0042", "title": "…", "abstract": "…", "authors": ["…"], "venue": "ICLR", "year": 2025, "url": "https://openreview.net/forum?id=…"}
```

If the venue is missing, it is taken from the file or folder name (`neurips_2024.jsonl` → NeurIPS).
Keep files under 50 MB each (split by conference / year; abstracts only, no PDFs).

```bash
cp ~/Downloads/neurips_2024.jsonl data/kb/raw/
git add data/kb/raw/neurips_2024.jsonl && git commit -m "kb: NeurIPS 2024 papers" && git push
# then rebuild the index (locally or on the VM after git pull)
docker compose up -d chromadb && docker compose run --rm --no-deps rag
```

While this folder holds no paper files (and no arXiv papers have been collected yet), `rag` builds no index
and the app's *why is it rising* panel says that no papers are available yet.
