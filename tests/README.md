# tests/

Unit tests for the pure functions of the pipeline. They need no Docker, no network and no API keys.

```bash
make test
# = cd services/preprocessing && uv run --with pytest --with scikit-learn pytest -q ../../tests
```

| Test | Checks |
|---|---|
| `test_clean_text_strips_markdown_and_whitespace` | markdown links are flattened and whitespace collapsed (`preprocessing.clean_text`) |
| `test_author_hash_is_stable_and_anonymous` | same input → same 16-character hash, the name is not recoverable, `[deleted]` → `None` |
| `test_near_duplicates_detected` | near-identical posts are flagged by 5-shingle Jaccard |
| `test_normalize_hn` | Hacker News records map to the unified schema and HTML is stripped |
| `test_chunking_overlap` | RAG chunks of 120 words overlap by 30; short posts stay one chunk |
| `test_trend_label_and_precision` | the "emerging" label and precision@k in `trends` |

The tests import the service modules directly from `services/*/src`.
