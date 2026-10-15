# data/kb/raw/: paper knowledge base for RAG

Put the conference paper files here (NeurIPS / ICML / ICLR, and optionally extra arXiv exports).
They are imported manually (no crawler) and **committed to git**. The `rag` container indexes every
`.jsonl`, `.json`, `.csv` and `.parquet` file in this folder (sub-folders are fine; this README is ignored).

One paper per row. Required: `title`, `abstract`. Recommended: `paper_id`, `authors`, `venue`, `year`, `url`.
Full format and accepted column aliases: [services/rag/README.md](../../../services/rag/README.md#paper-file-format).

```json
{"paper_id": "iclr2025-0042", "title": "…", "abstract": "…", "authors": ["…"], "venue": "ICLR", "year": 2025, "url": "https://openreview.net/forum?id=…"}
```

Keep files under 50 MB each (split by conference / year; abstracts only, no PDFs).
After adding files: `git add data/kb/raw/ && git commit && git push`, then on the VM `git pull && docker compose run --rm rag`.
