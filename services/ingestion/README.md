# ingestion: data collector

First stage of the pipeline. Collects public AI/ML discussion and writes it unchanged into a new,
versioned **raw snapshot**.

```
Reddit (PRAW) ─┐
X (API v2) ────┼──► ingestion ──► data/raw/<sid>/{reddit,x,hn}.jsonl + manifest.json
HN (Algolia) ──┤                  data/raw/LATEST
sample files ──┘ (fallback)
```

## Sources

| Source | Library | Needs | What is collected (`configs/pipeline.yaml → ingestion`) |
|---|---|---|---|
| Reddit | `praw` (read-only) | `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET` | newest posts from AI/ML subreddits + top comments + keyword searches |
| X | `tweepy` | `X_BEARER_TOKEN` (paid tier) | recent-search queries and selected accounts |
| Hacker News | `urllib` → Algolia API | nothing | stories + comments for 15 AI/ML queries, last 35 days |
| Sample | none | nothing | `data/sample/*.jsonl` (synthetic, `synthetic: true`) |

## Modes (`INGESTION_MODE` or `ingestion.mode`)

- `auto` (default): use every real source that is available; fall back to the synthetic sample only if nothing was collected.
- `api`: like `auto`, but fail instead of falling back.
- `sample`: synthetic sample only (offline demo, tests).

One failing source never stops the run (errors are logged and the next source is tried).
Rows are deduplicated by ID within a snapshot. HTTP calls retry 3 times.

## Code map (`src/ingestion/main.py`)

| Function | Role |
|---|---|
| `reddit_credentials()` | read Reddit keys from the environment, or `None` |
| `collect_reddit()`, `_submission_to_row()` | posts, top comments and keyword searches per subreddit |
| `collect_x()` | X API v2 recent search |
| `collect_hn()`, `_get_json()` | Algolia search with retries |
| `read_sample()`, `write_jsonl()` | fallback data and output |
| `main()` | creates the snapshot ID, runs the sources, writes the manifest, updates `raw/LATEST` |

## Output

- `reddit.jsonl`, `x.jsonl`, `hn.jsonl`: one raw record per line (only for sources that returned data)
- `manifest.json`: parameters, which source was used (`api` / `sample`), row count and SHA-256 per file, image version and git commit

## Run

```bash
docker compose run --rm ingestion                     # new snapshot
INGESTION_MODE=sample docker compose run --rm ingestion
scripts/run_local.sh ingestion                        # without Docker
```

Responsible use: public posts only; usernames stay in the raw layer and are hashed by `preprocessing`.
