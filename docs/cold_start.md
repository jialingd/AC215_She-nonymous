# Cold starts of the api on Cloud Run

`researchpulse-api` scales to zero. The first request after a quiet period starts a new instance, which has to
download the latest snapshot from the bucket and load it into memory before it can answer. Before MS4 that took
10–60 s, and each screen loaded its own part lazily (dashboard: warehouse; topic page: Chroma index; Explore: post
embeddings), so the slow moment came back on every new screen.

## What changed

| Measure | Where | Effect |
|---|---|---|
| **Warm-up on the first request** | `api/warmup.py` | The request that starts an instance also starts a background warm-up: trends/topics/warehouse first, then the Chroma index and the post embeddings in parallel. The dashboard is ready as soon as its data is loaded; the rest loads while the user reads it, so the topic page, Explore and the assistant are fast afterwards. |
| **Parallel downloads** | `warmup.prefetch` | Small files (the Chroma index has many) are downloaded by 8 threads; files ≥ 64 MB (warehouse, `embeddings.npy`) in 32 MB chunks by 8 threads each (`google-cloud-storage` transfer_manager). `remote.pull()` then finds them up to date and skips them. |
| **No double loading** | `warmup.wait_until_ready` middleware | A request that arrives during the warm-up waits for the step it needs instead of loading the same data again in parallel (which would double the memory peak on a 4 GiB instance). `/health` never waits. |
| **Startup CPU boost** | `scripts/deploy_api.sh` `--cpu-boost` | More CPU while the instance starts (parquet decoding, index loading); billed only during start-up. |
| **Optional warm instance** | `API_MIN_INSTANCES=1 just deploy-api` | One instance always running: no cold start at all. Use it for the demo / grading period, then redeploy with 0. Costs an idle instance (2 vCPU / 4 GiB) around the clock; check the Cloud Run pricing page for the current rate. |
| **Precomputed explanations** (MS5) | `api/precompute.py`, `just precompute-explanations` | The "why is it rising" answers of the top 50 topics are generated once per snapshot and read from `explanations/<sid>/explanations.json`: no retrieval and no Gemini call when a user opens a topic, also right after a cold start. Details: [api README](../src/api-service/README.md#precomputed-explanations-ms5). |
| **Honest UI** | frontend `Loading`, chat widget | After 4–5 s of waiting the app says "Waking up the server – the first request after a quiet period can take up to a minute" instead of looking broken. |

`GET /api/warmup` shows the progress (`ready`, seconds per step, files downloaded). `WARMUP=0` turns the warm-up off;
by default it runs only when `DATA_BUCKET` is set, i.e. when there is something to download.

## Measuring it

```bash
API=$(gcloud run services describe researchpulse-api --region us-east1 --format 'value(status.url)')
time curl -s -o /dev/null $API/api/trends?limit=5      # first request after idle (cold)
curl -s $API/api/warmup | python3 -m json.tool          # seconds per warm-up step
time curl -s -o /dev/null "$API/api/posts/search?q=diffusion"   # after the warm-up: fast
```

Cloud Logging: `jsonPayload.message:"warm-up done"` and `jsonPayload.message:"waited"` show how long instances
and requests spent warming up.

## Further options (not done)

* **Smaller downloads:** let topic_model also write a float16 copy of `embeddings.npy` (half the size), and have the
  api read only the parquet columns it needs.
* **Cloud Storage FUSE volume** (Cloud Run volume mount of the bucket): files are read on demand instead of
  downloaded first; worth testing for the Chroma index.
* **Scheduled ping** (Cloud Scheduler hitting `/health` every 10 minutes during working hours): keeps an instance
  warm more cheaply than min-instances, but is a workaround rather than a guarantee.
