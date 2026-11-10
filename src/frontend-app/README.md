# frontend: web app

Static single-page app (HTML + vanilla JS + CSS) served by **nginx**. It implements the three screens from
the MS1 mock-up against the real backend, plus an evidence-search page.

| Screen | What it shows | API calls |
|---|---|---|
| 1. Emerging trends dashboard | topic cards ranked by the LSTM: P(grow) (LSTM probability that the topic grows ≥ 1.3× next week), rule score, 7-day volume, week-over-week change, sources, 28-day sparkline; which model ranked the list; research-area filter | `/api/trends` |
| 2. Topic detail | P(grow), growth curve by source (community activity: Hacker News / Hugging Face vs arXiv papers), *why is it rising* (papers retrieved from the knowledge base + optional LLM), representative posts, arXiv papers, communities, related topics | `/api/topics/{id}`, `/api/topics/{id}/explain` |
| 3. Researcher view | the same ranking with the persona's research area first, watchlist | `/api/trends`, `/api/watchlist` |
| Search evidence | raw RAG retrieval for any query | `/api/search` |

## Files

| File | Role |
|---|---|
| `index.html` | page shell and navigation |
| `app.js` | routing between screens, fetch calls, rendering |
| `styles.css` | styling |
| `nginx.conf.template` | serves the files and proxies `/api/`, `/docs`, `/openapi.json`, `/health` to `$API_UPSTREAM` (default `http://api:8000`, on Cloud Run the api service URL); listens on `$PORT` (80 locally, 8080 on Cloud Run). The nginx image renders the template at start-up |
| `Dockerfile` | `nginx:1.27-alpine` + the files above |

Because nginx proxies `/api`, the browser only talks to one origin (no CORS setup needed).

## Run

```bash
docker compose up -d frontend     # http://localhost:8080 (FRONTEND_PORT to change)
```

On the GCP VM, open port 8080 to your IP or use an SSH tunnel (see [`docs/setup_vm.md`](../../docs/setup_vm.md)).

## Cloud Run (MS3)

```bash
just push-images            # builds linux/amd64 images and pushes them to Artifact Registry (tag = git sha)
just deploy-frontend        # Cloud Run service researchpulse-frontend, API_UPSTREAM = the deployed api's URL
```

Settings and the reasoning are in [`scripts/deploy_frontend.sh`](../../scripts/deploy_frontend.sh). The only
difference from the local container is the environment: Cloud Run sets `PORT=8080` and the script sets
`API_UPSTREAM=https://researchpulse-api-....run.app`, which nginx proxies with SNI (`proxy_ssl_server_name on`).
On the public URL the watchlist is read-only (`WATCHLIST_WRITE` unset on the api), so the add/remove buttons are
disabled. Check a deployment with `just smoke-cloud` (the smoke test against both public URLs).

