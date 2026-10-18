# configs/

`pipeline.yaml` is the single configuration file shared by every container (mounted read-only at
`/app/configs`). Changing a value here changes the `params` recorded in that stage's `manifest.json`,
so every output can be traced back to the settings that produced it.

| Section | Main keys |
|---|---|
| `ingestion` | `mode` (auto / api); one block per source: `hackernews` (`min_points`, popularity `tiers`, AI/ML filter: `ai_tlds`, `arxiv_categories`, `semantic_threshold`, `semantic_threshold_research`, `embedding_model`; lagged window: `window_start_days_ago`, `window_end_days_ago`, `chunk_days`, `max_days_per_run`), `arxiv` (`categories`, lagged window: `start_date`, `window_end_days_ago`, `max_days_per_run`; API: `page_size`, `delay_seconds`, `timeout_seconds`, `retries`), `huggingface` (kinds, `days_back`, `limit`); every block has `enabled` |
| `preprocessing` | `min_chars`, `max_chars`, `english_only`, `near_duplicate_threshold`, `author_hash_salt_env` |
| `topic_model` | embedding backend and model, `clustering`, `min_topic_size`, UMAP settings, `kmeans_k`, `top_n_words`, `random_state`, `extra_stopwords` |
| `trends` | aggregation period, short and long windows, `growth_label_ratio`, `min_topic_posts`, `top_k` for precision@k; `sequence_model` = the **primary LSTM** (`enabled`, `lookback`, `hidden`, `epochs`, `batch_size`, `learning_rate`, `seed`, `min_train_sequences`) |
| `rag` | knowledge base: `kb_dir` (`kb/raw`), `venues` (NeurIPS / ICML / ICLR); embedding model, `chunk_words`, `chunk_overlap`, `collection`, `example_queries`, `top_k` |

Secrets and switches that differ per machine (API keys such as `HF_TOKEN`, `GEMINI_API_KEY`, `INGESTION_MODE`,
`EMBEDDING_BACKEND`, `TOPIC_EXPERIMENTS`, GCP project, the shared bucket `DATA_BUCKET` and
`GOOGLE_APPLICATION_CREDENTIALS`) live in `.env` (template: `.env.example`), which is never committed; the
service-account key itself lives in `secrets/`, also never committed. Environment variables override the matching config value.

The data-driven checks behind the preprocessing values and the stop-word list are in
[`notebooks/eda.ipynb`](../notebooks/eda.ipynb).
