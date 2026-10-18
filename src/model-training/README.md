# topic_model: topic model

Groups all warehouse posts into semantic topics. `trends` builds its daily topic series (and the LSTM
its training windows) on these topic assignments.

```
warehouse/posts.parquet ──► embed (MiniLM) ──► UMAP 5-d ──► HDBSCAN ──► c-TF-IDF keywords
                                                                     │
                                         data/topics/<sid>/ ◄────────┘
```

## Model

| Step | Implementation | Setting (`configs/pipeline.yaml → topic_model`) |
|---|---|---|
| Embeddings | fastembed `sentence-transformers/all-MiniLM-L6-v2` (ONNX, 384-d, CPU); TF-IDF + SVD with `EMBEDDING_BACKEND=tfidf` | `embedding_backend`, `embedding_model` |
| Embedding input + cache | first 300 characters of each post (title + start of the abstract; CPU time grows with text length); vectors cached by `post_id` in `data/cache/embeddings/` and the bucket, so a run only embeds new posts; progress logged every 5,000 posts, cache checkpointed every 50,000 | `embed_max_chars` |
| Fit on a sample | BERTopic is fitted on a random sample of 50,000 posts, then every post is assigned with `transform()`; outliers go to the nearest topic by embedding similarity | `fit_sample` (0 = fit on all) |
| Dimensionality reduction | UMAP, 5 components, cosine | `umap_n_neighbors: 15`, `umap_n_components: 5` |
| Clustering | HDBSCAN (`eom`); outliers reassigned by c-TF-IDF | `min_topic_size: 15` |
| Keywords | c-TF-IDF, 1–2 grams, English + `extra_stopwords` | `top_n_words: 8` |
| Simpler baseline | KMeans | `kmeans_k` |

With `TOPIC_EXPERIMENTS=1`, a small grid (BERTopic `min_topic_size` ∈ {5, 8, 15}, KMeans k ∈ {6, 8, 12})
runs, and every variant is appended to `data/experiments/topic_model.jsonl` with the number of topics,
outlier fraction, silhouette, topic diversity and fit time. Only the variant selected in the config is
written as this stage's output. Results: [`docs/experiments.md`](../../docs/experiments.md).

## Output (`data/topics/<sid>/`)

| File | Content |
|---|---|
| `doc_topics.parquet` | `post_id, topic_id` |
| `topics.json` | per topic: id, label, keywords, size, sources, communities, linked arXiv ids, representative posts (closest to the centroid) |
| `embeddings.npy` | post embeddings, same row order as `doc_topics.parquet` |
| `embedder.joblib` | fitted embedder (needed for the TF-IDF backend, so queries share the same space) |
| `manifest.json` | params, metrics, model version `topics-baseline-v0.2`, data lineage |

## Code map (`topic_model/main.py`)

`build_topic_model()` (BERTopic or KMeans) → `fit_variant()` (fit + log one grid variant) →
`evaluate()` (number of topics, outliers, silhouette, diversity) → `main()`.

## Run

```bash
docker compose run --rm topic_model
TOPIC_EXPERIMENTS=0 docker compose run --rm topic_model   # skip the grid
```

The first run downloads MiniLM (~90 MB) into `data/.model_cache`; UMAP/numba JIT adds ~20 s.
