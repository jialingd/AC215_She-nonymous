# Monitoring (MS3)

What is watched, where it shows up, and how to look at it. Everything is built on **Cloud Logging** and the
**Cloud Run metrics** that Google collects for every service; no extra agent or dashboard product.

## 1. What is monitored

| Signal | Where it comes from | Where to see it |
|---|---|---|
| Every API request: method, path, status, latency, client, trace id | `log_requests` middleware in `src/api-service/api/main.py` — one JSON line per request on stdout, parsed by Cloud Logging into `httpRequest` + `jsonPayload` | Logs Explorer (queries below), `just cloud-logs` |
| Errors: 4xx as WARNING, 5xx and unhandled exceptions (with traceback) as ERROR | same middleware; `log.exception` on an uncaught error | Logs Explorer `severity>=ERROR`; Cloud Run → Logs tab (errors highlighted) |
| LLM failures: Gemini unreachable / quota | `generate()` in `api/main.py` returns the template answer with `llm_error` and logs a WARNING instead of a 500 | Logs Explorer `jsonPayload.message:"Gemini"` |
| **Data freshness** (rules-based): age of the trends snapshot the api serves, rows per stage, warehouse newer than the served snapshot (= a nightly run died after preprocessing) | `freshness()` in `api/main.py`, computed from the stage manifests; WARNING when stale (`STALE_AFTER_HOURS`, default 36: one nightly run plus slack) | `GET /api/meta` → `freshness`; Logs Explorer `jsonPayload.message:"stale"` |
| Traffic, latency percentiles, 5xx rate, instance count, CPU / memory per instance, cold starts | Cloud Run built-in metrics (Cloud Monitoring), no code | Cloud Console → Cloud Run → `researchpulse-api` → **Metrics** |
| Nightly pipeline runs (ingestion → preprocessing) | Cloud Run Jobs executions + Workflows executions | `just nightly-status`; Cloud Run → Jobs → Logs |
| Training runs | W&B (loss per epoch, precision@5, params) | W&B project `researchpulse`; `docs/experiments.md` |

## 2. How the log lines look

On Cloud Run `rp_common.logging_utils` switches to JSON automatically (`K_SERVICE` is set by the platform;
`LOG_FORMAT=json` forces it locally, `LOG_FORMAT=text` forces plain text). One request:

```json
{"severity": "INFO", "message": "GET /api/trends -> 200 in 41 ms", "stage": "api", "logger": "api",
 "time": "2026-11-09T21:14:03Z", "path": "/api/trends", "latency_ms": 41.2,
 "httpRequest": {"requestMethod": "GET", "requestUrl": "https://.../api/trends?limit=5", "status": 200,
                 "latency": "0.041s", "remoteIp": "169.254.1.1", "userAgent": "curl/8.7.1"},
 "logging.googleapis.com/trace": "projects/unique-voice-511517-b8/traces/4b5e..."}
```

Cloud Logging lifts `severity` into the entry's severity, `httpRequest` into the entry's http fields and the
trace key into `trace`, so the line is grouped with Cloud Run's own request log of the same request. Locally
(`docker compose logs api`) the same event is one text line: `2026-11-09T21:14:03 [api] INFO GET /api/trends -> 200 in 41 ms`.

## 3. Logs Explorer queries

Cloud Console → Logging → Logs Explorer, project `unique-voice-511517-b8` (or `just cloud-logs` for the last 20
lines from a terminal). Needs `roles/logging.viewer`.

```text
# all api request lines
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" jsonPayload.stage="api"

# server errors (5xx + unhandled exceptions with traceback)
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" severity>=ERROR

# slow requests (> 2 s), e.g. /explain waiting on retrieval + Gemini
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" httpRequest.latency>"2s"

# one endpoint
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" jsonPayload.path="/api/search"

# data-freshness warnings and LLM fallbacks
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" severity=WARNING
  (jsonPayload.message:"stale" OR jsonPayload.message:"warehouse" OR jsonPayload.message:"Gemini")

# frontend (nginx access log, plain text)
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-frontend"
```

## 4. Cloud Run metrics

Cloud Console → Cloud Run → `researchpulse-api` → **Metrics**: request count by response code, request latency
(p50 / p95 / p99), container instance count, CPU and memory utilisation, billable instance time. The api
holds the whole warehouse plus the Chroma index in memory, so **memory utilisation** is the one to watch after
a few nightly updates (`lru_cache(maxsize=1)` keeps one snapshot; the limit is 4Gi, `scripts/deploy_api.sh`).
Screenshots: `docs/evidence/screenshots/ms3_cloud_logging_requests.png`, `ms3_cloud_logging_warnings.png`, `ms3_cloud_run_metrics.png`, `ms3_cloud_run_metrics_resources.png`.

## 5. Checking a deployment

```bash
just smoke-cloud                # the smoke test (health, meta, trends, topic, explain, search, frontend proxy)
                                # against the public URLs read from Cloud Run
curl -s $API_URL/api/meta | python3 -m json.tool | grep -A8 freshness   # data freshness as the api sees it
just cloud-logs                 # last 20 api log lines
```

## 6. Not done (yet)

No alerting policy (Cloud Monitoring could notify on `severity>=ERROR` or on the freshness WARNING); no
uptime check; no per-user watchlist persistence (the watchlist is read-only on the public URL). See `TODO.md`.


## Model monitoring and alerts (MS4)

**Model monitoring** (`src/trend-scoring/trends/monitoring.py`, runs at the end of every trends stage, output
`trends/<sid>/monitoring.json`, served by `GET /api/meta` as `model_monitoring`, W&B summary `monitoring/*`):

| Check | What | Alert when |
|---|---|---|
| Input drift | PSI of each LSTM / logreg feature: training period (backtest train dates, weekly) vs the latest day | any feature PSI > 0.25 |
| Prediction drift | PSI of this run's trend scores vs the previous run's (`monitoring/predictions.jsonl`) | PSI > 0.25 |
| Realized precision@5 | every run stores its top-5 topics; once 7 days of data exist after that as-of date, the real label (grew >= 1.3x) is computed. Topic ids change between topic-model runs, so each stored topic is matched to the current topic holding most of its member posts | precision@5 < 0.30 with >= 3 topics matched (base rate ~0.2) |

Thresholds: `configs/pipeline.yaml` -> `trends.monitoring`. Each alert is a WARNING line starting with
`model monitoring:` (from the Vertex AI job, and again from the api whenever `/api/meta` is read).

**Alerts** (`just setup-alerts`, `scripts/setup_alerts.sh`, e-mail to `ALERT_EMAIL`):

| Policy | Source |
|---|---|
| ResearchPulse: api errors | log metric `researchpulse_api_errors`: api severity >= ERROR |
| ResearchPulse: data freshness | log metric `researchpulse_data_freshness`: api WARNING "data is stale" / "warehouse ... is newer" |
| ResearchPulse: model monitoring | log metric `researchpulse_model_monitoring`: WARNING "model monitoring:" (Vertex AI jobs + api) |
| ResearchPulse: researchpulse-api-health failing | uptime check `GET /health` every 15 min from 3 regions |
| ResearchPulse: researchpulse-frontend failing | uptime check `GET /` every 15 min |
