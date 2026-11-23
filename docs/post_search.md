# Post search: any term → weekly mention curve (MS4)

`GET /api/posts/search` lets a user ask "how often do people talk about *X*?" for **any** phrase, over **every**
post in the warehouse (~280k Hacker News / arXiv / Hugging Face posts since 2023-09), whether or not the topic model
turned it into a topic and whether or not it is in the LSTM's top 50. The React screen is `#/explore`.

Code: `src/api-service/api/post_search.py` · tests: `src/api-service/tests/test_post_search.py` (unit + system) and
`src/frontend-app/e2e/app.spec.mjs` (browser).

## How it works

```
query ──► MiniLM (same backend/model as topic_model, from topics/<sid>/manifest.json)
           │
           ▼
topics/<sid>/embeddings.npy (one row per post, row order = doc_topics.parquet; already computed by topic_model)
  normalized once per snapshot → float16 in memory (~215 MB for 280k × 384)
           │  cosine ≥ min_sim                     text contains the phrase (case-insensitive)
           └──────────────► semantic  ∪  lexical ◄──────────────┘
                                   │
                      group by week (Monday) → mentions, per source, share of all posts that week
```

* **No new embeddings, no new index.** The topic model already embeds every post (cached by post_id); the api
  reuses its output and only embeds the query. Brute-force scoring takes ~0.3 s for 280k posts on 2 vCPUs.
* **Hybrid matching.** MiniLM is weak on short keyword queries and exact names, so an exact-phrase match is OR-ed in.
  `mode=semantic|lexical|hybrid` switches; `min_sim` sets the cosine threshold (default 0.45, env
  `POST_SEARCH_MIN_SIM`). The threshold should be checked on real queries: look at the example posts for 3–5 terms
  and raise it if unrelated posts show up.
* **Read the share, not the count.** Total volume grows over time (more arXiv papers every year, HN from 2023-09),
  so raw counts rise for almost any query. The UI plots the share by default; `summary.recent_vs_prior_share`
  compares the last 12 weeks with the 12 before.
* **Degrades instead of failing.** Without `embeddings.npy` (or if its row count does not match the posts) the
  endpoint falls back to exact matching and says `semantic_available: false`; that is also what the e2e stack uses.

## Request / response

| Parameter | Default | |
|---|---|---|
| `q` | required, 3–200 chars | term or phrase |
| `mode` | `hybrid` | `hybrid`, `semantic`, `lexical` |
| `min_sim` | 0.45 | 0.2–0.95, cosine threshold for a semantic match |
| `k` | 10 | 1–50 example posts |

```json
{"query": "decision models", "mode": "hybrid", "min_sim": 0.45, "snapshot_id": "...", "semantic_available": true,
 "matches": {"total": 212, "semantic": 180, "lexical": 64, "searched": 281034},
 "summary": {"mentions": 212, "peak_week": "2025-09-01", "peak_mentions": 8, "recent_vs_prior_share": 1.42, "window_weeks": 12},
 "partial_last_week": true,
 "weekly": [{"week": "2023-08-28", "mentions": 0, "total": 812, "share": 0.0, "hn": 0, "arxiv": 0, "hf": 0}, "..."],
 "topics": [{"topic_id": 17, "label": "...", "posts": 68, "share_of_matches": 0.32}],
 "posts": [{"post_id": "...", "platform": "hn", "created_at": "...", "text": "...", "similarity": 0.71, "match": "both", "topic_id": 17, "...": "..."}]}
```

Errors: 422 for invalid parameters, 503 before the first pipeline run.

## Resources

The api keeps one snapshot's vectors in memory (`lru_cache(maxsize=1)`, like `_load`). On Cloud Run that adds
~215 MB to the ~2.6 GB the api uses of its 4 GiB; the first search after a cold start also downloads
`embeddings.npy` (~430 MB) and takes a few seconds longer. If memory gets tight: raise the service to 6 GiB, or
let topic_model write a float16 copy of the matrix.
