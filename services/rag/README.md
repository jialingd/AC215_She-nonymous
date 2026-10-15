# rag: knowledge-base builder (LLM track)

Builds the retrieval index that grounds the app's *why is this topic rising?* explanations in real posts.
The LLM never predicts trends; it only summarizes evidence retrieved from here.

```
warehouse + topic ids ──► chunk (120 words, 30 overlap) ──► embed (MiniLM) ──► ChromaDB collection
                                                                           └─► data/rag/<sid>/
```

## Design

| Step | Implementation | Setting (`configs/pipeline.yaml → rag`) |
|---|---|---|
| Chunking | word windows; most posts fit in one chunk | `chunk_words: 120`, `chunk_overlap: 30` |
| Metadata | `post_id, platform, community, created_at, day, topic_id, score, url` | n/a |
| Embeddings | fastembed all-MiniLM-L6-v2 (384-d); TF-IDF fallback | `embedding_backend`, `embedding_model` |
| Vector DB | ChromaDB server container (`CHROMA_HOST`/`CHROMA_PORT`), or embedded at `data/chroma` | `collection: researchpulse_posts` |
| Retrieval demo | `example_queries`, top-k | `top_k: 5` |

The collection name includes the embedder name, so TF-IDF and MiniLM indexes never mix.

## Output

- ChromaDB collection (persisted by the `chromadb` container in `data/chroma_server`)
- `data/rag/<sid>/chunks.parquet`: `chunk_id, post_id, text` + metadata
- `data/rag/<sid>/retrieval_examples.json`: each example query with its top-k chunks and similarities
- `data/rag/<sid>/embedder.joblib` (TF-IDF backend only), `manifest.json`

A worked query → context example: [`docs/rag.md`](../../docs/rag.md).

## Code map (`src/rag/main.py`)

`chunk_text()` → `make_chunks()` → `chroma_client()` / `collection_name()` → `main()` (index + demo queries).
At runtime the same retrieval is served by `services/api` (`retrieve()`).

## Run

```bash
docker compose up -d chromadb && docker compose run --rm rag
curl "http://localhost:8000/api/search?q=diffusion%20models%20for%20text&k=5"   # via the api
```
