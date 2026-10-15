# configs/

`pipeline.yaml` is the single configuration file shared by every container (mounted read-only at
`/app/configs`). Changing a value here changes the `params` recorded in that stage's `manifest.json`,
so every output can be traced back to the settings that produced it.

| Section | Main keys |
|---|---|
| `ingestion` | `mode` (auto / api / sample), Hacker News queries and `days_back`, subreddits and search queries, X accounts and queries, sample file paths |
| `preprocessing` | `min_chars`, `max_chars`, `english_only`, `near_duplicate_threshold`, `author_hash_salt_env` |
| `topic_model` | embedding backend and model, `clustering`, `min_topic_size`, UMAP settings, `kmeans_k`, `top_n_words`, `random_state`, `extra_stopwords` |
| `trends` | aggregation period, short and long windows, label ratio, minimum posts, `k` for precision@k |
| `rag` | embedding model, `chunk_words`, `chunk_overlap`, `collection`, `example_queries`, `top_k` |

Secrets and switches that differ per machine (API keys, `INGESTION_MODE`, `EMBEDDING_BACKEND`,
`TOPIC_EXPERIMENTS`, GCP project and bucket) live in `.env` (template: `.env.example`), which is never committed.
Environment variables override the matching config value.

The data-driven reasons for the preprocessing values and the stop-word list are in
[`notebooks/eda.ipynb`](../notebooks/eda.ipynb).
