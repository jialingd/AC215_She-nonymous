# RAG pipeline: a paper knowledge base for evidence-grounded trend explanations

**Why we need it.** For every emerging topic the app explains *why* it is rising, and the explanation
must cite real research. The trend models (`topic_model`, `trends`) detect trends from the daily
data (Hacker News, arXiv, Hugging Face). The LLM never predicts trends: it
only summarizes papers that we retrieve for the topic.

## Two data flows

| | Trend detection (daily pipeline) | Knowledge base (RAG) |
|---|---|---|
| Data | Hacker News, arXiv, Hugging Face | NeurIPS / ICML / ICLR papers only (arXiv is a trend signal, not indexed) |
| How it arrives | `ingestion` collectors, every night | imported manually and committed to git in **`data/kb/raw/`** |
| Processed by | `preprocessing → topic_model → trends` | `rag` (normalize → dedup → chunk → embed → ChromaDB) |
| Used for | ranking topics | *why is it rising* evidence + LLM explanation, search page |

`src/rag-indexer/` is the processing code only. The paper files are a static, curated corpus committed
to git in `data/kb/raw/` (no crawler; metadata + abstracts only).

## Design

| Step | Implementation | Setting (`configs/pipeline.yaml → rag`) |
|---|---|---|
| Sources | every `.jsonl / .json / .csv / .parquet` under `data/kb/raw/`, filtered to the configured venues | `kb_dir: kb/raw`, `venues: [NeurIPS, ICML, ICLR]` |
| Normalization | column aliases (e.g. `summary` → `abstract`, `conference` → `venue`); venue guessed from the file name if missing; rows without title or abstract dropped | n/a |
| Dedup | by `paper_id`, then by normalized title; a conference version wins over its arXiv preprint | n/a |
| Chunking | `title + ". " + abstract`, word windows; most abstracts are one chunk | `chunk_words: 200`, `chunk_overlap: 40` |
| Metadata | `post_id` (= paper id), `title`, `platform` (`conference` / `arxiv`), `community` (e.g. `ICLR 2025`), `venue`, `year`, `day`, `url` | n/a |
| Vectorization | MS5: the MiniLM fine-tuned on this knowledge base (`src/embedding-tuner`), ONNX export `models/embedding/<sid>/onnx` run by fastembed (384-d, CPU, 128 tokens); until MS4 fastembed `sentence-transformers/all-MiniLM-L6-v2` (256 tokens). TF-IDF + SVD with `EMBEDDING_BACKEND=tfidf` | `embedding_backend`, `embedding_model` |
| Vector DB | ChromaDB server container, cosine distance; collection name includes the model version (`researchpulse_papers_ft-<sid>`); the api embeds queries with the model the rag manifest names | `collection: researchpulse_papers` |
| Incremental | fingerprint = SHA-256 of KB files + settings (incl. `venues`); unchanged → reuse the collection, so nightly runs do not re-embed | n/a |
| Empty knowledge base | no paper files → warning, no index, exit 0; the API returns "no papers yet" | n/a |
| Retrieval (runtime) | `src/api-service` `retrieve()`: embed the question, top-k from ChromaDB | `top_k: 5` |
| Generation | optional Gemini call with an "answer only from these papers, cite [n]" prompt | `GEMINI_API_KEY` |

Paper file format and the step-by-step upload instructions are in
[src/rag-indexer/README.md](../src/rag-indexer/README.md#paper-file-format).

## Adding the papers you already scraped

1. Export each conference (or year) to one file with at least `title` and `abstract`, ideally
   `paper_id, authors, venue, year, url` too, e.g. `neurips_2024.jsonl`, `iclr_2025.csv`.
2. Put them in `data/kb/raw/` and commit them (`git add data/kb/raw/… && git commit && git push`);
   keep each file under 50 MB.
3. On the VM run `git pull`, then `docker compose up -d chromadb && docker compose run --rm --no-deps rag` (or wait for the next `just pipeline`).
4. Check `data/rag/<sid>/manifest.json` (`papers_by_venue`, `kb_files`) and the retrieval demo in
   `data/rag/<sid>/retrieval_examples.json`.

## End-to-end retrieval example

Every `rag` run answers the `example_queries` from the config and writes the top-k hits to
`data/rag/<sid>/retrieval_examples.json`. Result of the latest run
([`docs/evidence/20261020T064206Z-05709d/retrieval_examples.json`](evidence/20261020T064206Z-05709d/retrieval_examples.json)),
collection `researchpulse_papers_sentence-transformers_all-MiniLM-L6-v2` (31,090 NeurIPS / ICML / ICLR papers, 41,631 chunks), top 5 by cosine similarity:

**Query:** `What is known about diffusion models for text generation?`

| Rank | Similarity | Paper | Venue |
|---|---|---|---|
| 1 | 0.722 | Discrete Copula Diffusion | ICLR 2025 |
| 2 | 0.683 | Energy-Based Diffusion Language Models for Text Generation | ICLR 2025 |
| 3 | 0.675 | Text Generation with Diffusion Language Models: A Pre-training Approach with Continuous Paragraph Denoise | ICML 2023 |
| 4 | 0.675 | Periodic Materials Generation using Text-Guided Joint Diffusion Model | ICLR 2025 |
| 5 | 0.673 | AR-Diffusion: Auto-Regressive Diffusion Model for Text Generation | NeurIPS 2023 |

**Query:** `Which new methods scale inference-time reasoning in language models?`

| Rank | Similarity | Paper | Venue |
|---|---|---|---|
| 1 | 0.673 | A Theoretical Study on Bridging Internal Probability and Self-Consistency for LLM Reasoning | NeurIPS 2025 |
| 2 | 0.664 | Let Me Think! A Long Chain of Thought Can Be Worth Exponentially Many Short Ones | NeurIPS 2025 |
| 3 | 0.628 | Long Chain-of-Thought Reasoning Across Languages | ICLR 2026 |
| 4 | 0.627 | ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models | NeurIPS 2025 |
| 5 | 0.621 | Training Language Models to Reason Efficiently | NeurIPS 2025 |

Each hit in the JSON also carries the retrieved chunk text and the paper id. Rank 4 of the first query (materials
generation) shows a limit of dense retrieval on short queries: "text-guided diffusion" matches "text generation".
To reproduce: `just pipeline && just evidence`.

```bash
curl "http://localhost:8000/api/search?q=diffusion%20models%20for%20text&k=5"
curl "http://localhost:8000/api/topics/7/explain?k=4"   # papers retrieved for the topic's keywords + explanation
```

You can also use the **Search evidence** page in the app.

## Next (MS3)

- Switch the explanation prompt to cite venue + year.
- Hybrid retrieval (BM25 + dense) and a recency filter so explanations favour recent papers.
- Evaluate retrieval with a small hand-labelled set (precision@5).
- LLM topic labels instead of keyword triples.
