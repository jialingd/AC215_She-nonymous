# topic_model: baseline topic model

Groups all warehouse posts into semantic topics. This is the first model in the pipeline. `trends`
and `rag` both build on its topic assignments.

```
warehouse/posts.parquet ──► embed (MiniLM) ──► UMAP 5-d ──► HDBSCAN ──► c-TF-IDF keywords
                                                                │
                                         data/topics/<sid>/ ◄───┘
```

## Model

| Step | Implementation | Setting (`configs/pipeline.yaml → topic_model`) |
|---|---|---|
| Embeddings | fastembed `sentence-transformers/all-MiniLM-L6-v2` (ONNX, 384-d, CPU); offline fallback TF-IDF + SVD | `EMBEDDING_BACKEND` |
| Dimensionality reduction | UMAP, 5 components, cosine | `umap_n_neighbors: 15`, `umap_n_components: 5` |
| Clustering | HDBSCAN (`eom`); outliers reassigned by c-TF-IDF | `min_topic_size: 15` |
| Keywords | c-TF-IDF, 1–2 grams, English + `extra_stopwords` | `top_n_words: 8` |
| Simpler baseline | KMeans | `kmeans_k` |

With `TOPIC_EXPERIMENTS=1`, a small grid (BERTopic `min_topic_size` ∈ {5, 8, 15}, KMeans k ∈ {6, 8, 12})
runs, and every variant is appended to `data/experiments/topic_model.jsonl` with silhouette, topic
diversity, ARI against the synthetic ground truth, and fit time. Only the variant selected in the
config is written as this stage's output. Results: [`docs/experiments.md`](../../docs/experiments.md).

## Output (`data/topics/<sid>/`)

| File | Content |
|---|---|
| `doc_topics.parquet` | `post_id, topic_id` |
| `topics.json` | per topic: id, label, keywords, size, representative posts (closest to the centroid) |
| `embeddings.npy` | post embeddings, same row order as `doc_topics.parquet` |
| `embedder.joblib` | fitted embedder (needed for the TF-IDF backend, so queries share the same space) |
| `manifest.json` | params, metrics, model version `topics-baseline-v0.2`, data lineage |

## Code map (`src/topic_model/main.py`)

`build_topic_model()` (BERTopic or KMeans) → `fit_variant()` (fit + log one grid variant) →
`evaluate()` (silhouette, diversity, ARI) → `main()`.

## Run

```bash
docker compose run --rm topic_model
TOPIC_EXPERIMENTS=0 docker compose run --rm topic_model   # skip the grid
```

The first run downloads MiniLM (~90 MB) into `data/.model_cache`; UMAP/numba JIT adds ~20 s.
