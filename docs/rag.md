# RAG pipeline: a paper knowledge base for evidence-grounded trend explanations

**Why we need it.** For every emerging topic the app explains *why* it is rising, and the explanation
must cite real research. The trend models (`topic_model`, `trends`) detect trends from the daily
data (Hacker News, arXiv, Meta Kaggle, Hugging Face, Google Trends). The LLM never predicts trends: it
only summarizes papers that we retrieve for the topic.

## Two data flows

| | Trend detection (daily pipeline) | Knowledge base (RAG) |
|---|---|---|
| Data | HN, arXiv, Meta Kaggle, Hugging Face, Google Trends | NeurIPS / ICML / ICLR papers + arXiv papers |
| How it arrives | `ingestion` collectors, every day | conference papers: imported manually and committed to git in `data/kb/raw/`; arXiv: reused from the pipeline warehouse |
| Processed by | `preprocessing → topic_model → trends` | `rag` (normalize → dedup → chunk → embed → ChromaDB) |
| Used for | ranking topics | *why is it rising* evidence + LLM explanation, search page |

`src/rag-indexer/` is the processing code only. The paper files are a static, curated corpus committed
to git in `data/kb/raw/` (no crawler; metadata + abstracts only).

## Design

| Step | Implementation | Setting (`configs/pipeline.yaml → rag`) |
|---|---|---|
| Sources | every `.jsonl / .json / .csv / .parquet` under `data/kb/raw/` + warehouse rows with `platform == "arxiv"` | `kb_dir: kb/raw`, `include_pipeline_arxiv: true` |
| Normalization | column aliases (e.g. `summary` → `abstract`, `conference` → `venue`); venue guessed from the file name if missing; rows without title or abstract dropped | n/a |
| Dedup | by `paper_id`, then by normalized title; a conference version wins over its arXiv preprint | n/a |
| Chunking | `title + ". " + abstract`, word windows; most abstracts are one chunk | `chunk_words: 200`, `chunk_overlap: 40` |
| Metadata | `post_id` (= paper id), `title`, `platform` (`conference` / `arxiv`), `community` (e.g. `ICLR 2025`), `venue`, `year`, `day`, `url` | n/a |
| Vectorization | fastembed `sentence-transformers/all-MiniLM-L6-v2` (ONNX, 384-d, CPU); offline fallback TF-IDF + SVD | `embedding_backend`, `embedding_model` |
| Vector DB | ChromaDB server container, cosine distance; collection name includes the embedder | `collection: researchpulse_papers` |
| Incremental | fingerprint = SHA-256 of KB files + arXiv ids + settings; unchanged → reuse the collection | n/a |
| Retrieval (runtime) | `src/api-service` `retrieve()`: embed the question, top-k from ChromaDB | `top_k: 5` |
| Generation | optional Gemini call with an "answer only from these papers, cite [n]" prompt | `GEMINI_API_KEY` |

Paper file format and the step-by-step upload instructions are in
[src/rag-indexer/README.md](../src/rag-indexer/README.md#paper-file-format).

## Feeding the papers you already scraped

1. Export each conference (or year) to one file with at least `title` and `abstract`, ideally
   `paper_id, authors, venue, year, url` too, e.g. `neurips_2024.jsonl`, `iclr_2025.csv`.
2. Put them in `data/kb/raw/` and commit them (`git add data/kb/raw/… && git commit && git push`);
   keep each file under 50 MB.
3. On the VM run `git pull`, then `docker compose run --rm rag` (or wait for the next `just pipeline`).
4. Check `data/rag/<sid>/manifest.json` (`papers_by_venue`, `kb_files`) and the retrieval demo in
   `data/rag/<sid>/retrieval_examples.json`.

## End-to-end retrieval example

Offline run with the synthetic sample knowledge base (`data/sample/kb/`) plus synthetic arXiv papers
and the TF-IDF backend (430 papers after dedup: NeurIPS 16, ICML 15, ICLR 16, arXiv 383).

**Input query:** `What is known about diffusion models for text generation?`

| # | sim | venue | title |
|---|---|---|---|
| 1 | 0.816 | arXiv 2026 | Efficient non-autoregressive generation via masked diffusion for text |
| 2 | 0.799 | arXiv 2026 | On the role of masked diffusion for text in non-autoregressive generation |
| 3 | 0.764 | arXiv 2026 | Rethinking masked diffusion for text with non-autoregressive generation |
| 4 | 0.757 | arXiv 2026 | Masked diffusion for text: scaling laws and limits |
| 5 | 0.724 | arXiv 2026 | On the role of masked diffusion for text in diffusion language models |

All five hits belong to the diffusion-LM topic of the synthetic ground truth. With the real
conference files and MiniLM, the same file (`retrieval_examples.json`) is written on every run.

```bash
curl "http://localhost:8000/api/search?q=diffusion%20models%20for%20text&k=5"
curl "http://localhost:8000/api/topics/7/explain?k=4"    # papers retrieved for the topic's keywords + explanation
```

You can also use the **Search evidence** page in the app.

## Next (MS3)

- Upload the real NeurIPS / ICML / ICLR files and switch the explanation prompt to cite venue + year.
- Hybrid retrieval (BM25 + dense) and a recency filter so explanations favour recent papers.
- Evaluate retrieval with a small hand-labelled set (precision@5).
- LLM topic labels instead of keyword triples.
