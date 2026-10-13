# RAG pipeline (retrieval for evidence-grounded trend explanations)

**Why we need it.** For every emerging topic, the app explains *why* discussion is rising, and the explanation has to come from real posts. The LLM is not the trend predictor. The trend models rank topics, and the LLM only summarizes evidence that we retrieve.

## Design

| Step | Implementation | Setting (`configs/pipeline.yaml → rag`) |
|---|---|---|
| Data collection | the warehouse (all cleaned Reddit/X/HN posts across snapshots) | n/a |
| Chunking | word windows. Most posts fit in one chunk; long Reddit self-posts and HN threads are split with overlap | `chunk_words: 120`, `chunk_overlap: 30` |
| Metadata | `post_id, platform, community, created_at, day, topic_id, score, url` on every chunk | n/a |
| Vectorization | fastembed `sentence-transformers/all-MiniLM-L6-v2` (ONNX, 384-d, CPU). Offline fallback: TF-IDF + SVD | `embedding_backend`, `embedding_model` |
| Vector DB | ChromaDB server container, cosine HNSW, one collection per embedding backend, rebuilt each snapshot | `collection` |
| Retrieval | embed the query, take the top-k by cosine, optionally filtered by `topic_id` | `top_k: 5` |
| Generation (optional in MS2) | `GET /api/topics/{id}/explain` sends the retrieved chunks to Gemini with a "use only the evidence, cite [n]" prompt | `GEMINI_API_KEY` |

Code: `services/rag/src/rag/main.py` builds the index and runs the demo queries. `services/api/src/api/main.py` (`retrieve()`) serves retrieval at runtime.

## End-to-end retrieval example

This is from the `local-offline-sample` evidence run, which used the synthetic sample and the TF-IDF backend. The Docker run on the VM uses MiniLM and writes the same file, `data/rag/<sid>/retrieval_examples.json`.

**Input query:** `Which new methods are people using to scale inference-time reasoning?`

**Retrieved context (top 5):**

| # | sim | source | day | topic | text |
|---|---|---|---|---|---|
| 1 | 0.774 | x | 2026-10-05 | 0 | We just released code for inference-time search with longer reasoning traces. … |
| 2 | 0.712 | r/MachineLearning | 2026-09-27 | 0 | Question about inference-time search: how does inference-time search relate to reasoning RL on math? … |
| 3 | 0.694 | r/MachineLearning | 2026-08-31 | 0 | Anyone tried inference-time search? … Compared to reasoning RL on math, it seems more promising … |
| 4 | 0.671 | r/MachineLearning | 2026-10-09 | 0 | Anyone tried inference-time search? … Compared to longer reasoning traces … |
| 5 | 0.650 | x | 2026-10-10 | 0 | We just released code for inference-time search with thinking tokens budget. … |

All five hits come from topic 0 (`reasoning / decoding / verifier-guided decoding`), which is the correct topic in the synthetic ground truth.

**Input query:** `What are researchers saying about diffusion models for text generation?`
All five hits come from topic 7 (`diffusion / diffusion text`), with similarity 0.68–0.77.

Run it yourself:

```bash
curl "http://localhost:8000/api/search?q=diffusion%20models%20for%20text&k=5"
curl "http://localhost:8000/api/topics/7/explain?k=4"     # retrieval filtered to the topic + explanation
```

You can also use the **Search evidence** page in the app.

## Next (MS3)

- LLM topic labels instead of keyword triples.
- Hybrid retrieval (BM25 + dense).
- Time-filtered retrieval, for example only the last 14 days, so explanations focus on *recent* growth.
- Evaluate retrieval with a small hand-labelled set (precision@5).
