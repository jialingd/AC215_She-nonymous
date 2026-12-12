Demo snapshot for `just demo`, built by `scripts/make_demo_snapshot.py` from the served snapshot `20261130T213629Z-2b0a21`.
Rankings, daily series and related topics are complete; the posts are a sample (22,358 of 311,883: per topic the representative posts, the 10 newest and up to 40 more at random), text cut to 400 characters, without author hashes. No post embeddings (post search uses exact-phrase matching) and no rag index (built from data/kb/raw on the demo's first start).

The hot list (`trends/20261130T213629Z-2b0a21/hot.json`, the "Hot right now" list) was added on 2026-12-12. The served
snapshot was made before the hot list existed, so the file was computed afterwards with the pipeline's own code
(`trends/hot.py`, settings `trends.hot` in `configs/pipeline.yaml`) for the same as-of date, 2026-11-23, from a local
run on the next night's data (`20261201T033143Z-8e337e`): the Hacker News stories up to 2026-11-23 (51,257) and
their embeddings. 25 topics, Hacker News only (the warehouse had no Hugging Face articles yet). Points are as collected
by that run, so they can differ slightly from what the 2026-11-30 run saw. A demo snapshot rebuilt from a served
snapshot of 2026-12-12 or later carries the snapshot's own `hot.json` and does not need this step.
