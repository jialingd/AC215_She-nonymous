# ResearchPulse: Early Detection of Emerging AI/ML Research Trends

**AC215 Milestone 5: Deployment & Final Project Delivery** · Haoyang Yu, Esther Li, Bernice Yuan, Jialing Deng

[![CI](https://github.com/jialingd/AC215_She-nonymous/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jialingd/AC215_She-nonymous/actions/workflows/ci.yml)

ResearchPulse collects public AI/ML activity from Hacker News, arXiv and Hugging Face. It groups the documents into
semantic topics and ranks the topics that are small now but likely to grow, using an LSTM trained on every topic's
daily history. Each trend is explained with evidence retrieved from a knowledge base of NeurIPS, ICML and ICLR papers
and summarized by Gemini.

MS2 delivered a reproducible, containerized pipeline on one VM. MS3 turned it into a running system on GCP, and
**MS4 makes it a deployable application**: one command starts the whole app locally, and GitHub Actions lints,
builds and tests every push. The production setup from MS3 is unchanged:
experiments are tracked in W&B, training and the ML pipeline run on Vertex AI, the API and the web app are served by
Cloud Run, and production behavior is visible in Cloud Logging (structured request logs, data-freshness rules) and
Cloud Run metrics.

**MS5 takes it to production on Kubernetes**: the app runs on GKE Autopilot with autoscaling, CI/CD deploys every
merge to main after unit, integration and end-to-end tests, and retraining on Vertex AI is automated. A validation
gate decides whether a new model is served ([Milestone 5](#milestone-5)).

**Live app (GKE, MS5):** https://136-82-142-208.sslip.io (HTTP: http://34.75.247.35) · **Cloud Run (MS3):** https://researchpulse-frontend-128092105334.us-east1.run.app · **Live API:** `https://researchpulse-api-128092105334.us-east1.run.app` (public, read-only) · Swagger: `https://researchpulse-api-128092105334.us-east1.run.app/docs`

On Cloud Run, both services scale to zero: the first request after idle takes 10–60 s (the api downloads the latest snapshot; see [docs/cold_start.md](docs/cold_start.md)), later ones a few milliseconds.

Architecture (MS5, current). The GKE deployment is the production app; the Cloud Run services from MS3 stay up as a
second deployment of the same images. The MS3 diagram (Cloud Run only) is kept below for reference.

```mermaid
flowchart LR
  subgraph gh["GitHub Actions"]
    CI["CI: lint → build → unit / integration / e2e tests"]
    CD["CD (main): promote → deploy → smoke → rollback"]
    RT["Retrain: new data · ML code change · by hand"]
  end
  subgraph nightly["Nightly data run (Cloud Scheduler → Workflows → Cloud Run Jobs)"]
    ING["ingestion"] --> PRE["preprocessing"] --> HOT["daily hot list"]
  end
  subgraph vertex["Vertex AI"]
    PIPE["Pipelines (KFP):<br/>preprocessing → topic_model → trends → <b>validate</b>"]
  end
  subgraph gke["GKE Autopilot (production, MS5)"]
    INGR["HTTPS Ingress"] --> FE["frontend pods (HPA)"] --> API["api pods (HPA)<br/>Workload Identity"]
  end
  RUNS["Cloud Run (MS3)<br/>frontend + api"]
  GCS[("GCS bucket<br/>versioned snapshots<br/>+ LATEST pointers")]
  AR[("Artifact Registry<br/>container images")]
  WB["Weights & Biases"]
  GEM["Gemini on Vertex AI"]
  LOG["Cloud Logging + alerts"]
  U(("users"))

  CI --> CD -->|kubectl apply by digest| gke
  CD --> AR
  RT --> PIPE
  AR --> PIPE & gke & RUNS
  PRE --> GCS
  GCS <--> PIPE
  PIPE -->|"trends/LATEST moves<br/>only if the gate passes"| GCS
  PIPE --> WB
  GCS --> API & RUNS
  API & RUNS --> GEM
  gke & RUNS --> LOG
  U --> INGR
  U -.-> RUNS
```

<details><summary>MS3 architecture (Cloud Run only, before GKE)</summary>

```mermaid
flowchart LR
  subgraph nightly["Nightly data run (Cloud Scheduler → Workflows → Cloud Run Jobs)"]
    ING["ingestion"] --> PRE["preprocessing"]
  end
  subgraph vertex["Vertex AI"]
    PIPE["Pipelines (KFP):<br/>preprocessing → topic_model → trends"]
    JOB["Custom job:<br/>one training stage"]
  end
  GCS[("GCS bucket<br/>versioned snapshots<br/>+ model artifacts")]
  AR[("Artifact Registry<br/>container images")]
  WB["Weights & Biases<br/>params · loss · precision@5 · LSTM weights"]
  FE["Cloud Run<br/>researchpulse-frontend (nginx)"]
  RUN["Cloud Run<br/>researchpulse-api (FastAPI)"]
  GEM["Gemini on Vertex AI"]
  LOG["Cloud Logging<br/>JSON request logs · freshness WARNINGs<br/>+ Cloud Run metrics"]
  U(("user / TF"))

  PRE --> GCS
  AR --> PIPE & JOB & RUN & FE
  GCS <--> PIPE & JOB
  PIPE & JOB --> WB
  GCS --> RUN
  RUN --> GEM
  RUN & FE --> LOG
  U -->|HTTPS| FE
  FE -->|/api| RUN
```

</details>

Every component reads and writes the same GCS bucket, and every stage writes a versioned snapshot
`<stage>/<snapshot_id>/` with a `manifest.json` (§10). That bucket ties the pieces together: the nightly jobs write
new data, Vertex AI trains on a pinned snapshot and promotes it only through the validation gate, and the api (on GKE
and on Cloud Run) serves the latest promoted snapshot without a restart.

---

## Contents

- [Milestone 5](#milestone-5): [at a glance](#ms5-at-a-glance-requirement--where) · [prerequisites](#ms5-prerequisites-and-setup) · [deployment](#ms5-deployment) · [scaling](#ms5-scaling) · [ML workflow + validation gate](#ms5-ml-workflow-retraining-and-the-validation-gate) · [usage](#ms5-usage) · [known issues](#ms5-known-issues-and-limitations)
- [Milestone 4](#milestone-4): [at a glance](#ms4-at-a-glance-requirement--where) · [changes from MS3](#changes-from-milestone-3) · [CI pipeline](#ci-pipeline) · [tests and coverage](#ms4-tests-and-coverage) · [local quick start](#ms4-local-quick-start)
- [MS3 at a glance: requirement → where](#ms3-at-a-glance-requirement--where)
- [Changes from Milestone 2](#changes-from-milestone-2)
- [1. Reproduce training: W&B + Vertex AI custom job](#1-reproduce-training-wb--vertex-ai-custom-job)
- [2. Run the ML pipeline on Vertex AI Pipelines](#2-run-the-ml-pipeline-on-vertex-ai-pipelines)
- [3. Deploy the API and the app to Cloud Run](#3-deploy-the-api-and-the-app-to-cloud-run)
- [4. Use the API: endpoints and example calls](#4-use-the-api-endpoints-and-example-calls)
- [5. Monitoring and logs](#5-monitoring-and-logs)
- [6. Tests](#6-tests)
- [7. Evidence: screenshots](#7-evidence-screenshots)
- [8. Repository layout](#8-repository-layout) · [9. Local quick start](#9-local-quick-start-docker-compose) ·
  [10. Data versioning](#10-data-versioning) · [11. Models](#11-models-and-experiments) · [12. RAG](#12-rag-pipeline-llm-track) ·
  [13. Responsible data use](#13-responsible-data-use)

## Milestone 5

MS5 moves production onto **Kubernetes** and closes the loop from code and data to the served model:

- **Deployment.** The app runs on a GKE Autopilot cluster. Pulumi creates the infrastructure and the manifests are in
  `src/deployment/k8s/`. HorizontalPodAutoscalers scale the api and the frontend with the load.
- **CI/CD.** Every pull request runs the unit tests of every container and integration tests against the exposed
  API. Every merge to main promotes the tested images and rolls them out to the cluster, with a smoke test and
  automatic rollback.
- **ML workflow.** Retraining is automated: new data or a change to the ML code starts the Vertex AI pipeline.
  A **validation gate** at its end lets a new model reach users only if it beats fixed thresholds, the baselines and
  the model that is served now.

### MS5 at a glance: requirement → where

| MS5 requirement | What we built | Where |
|---|---|---|
| Deploy to a Kubernetes cluster | GKE Autopilot cluster `researchpulse` (Pulumi: cluster, static IPs, Workload Identity for the api pods and for GitHub Actions); Deployments + Services for api and frontend, HTTPS Ingress with a Google-managed certificate | [src/deployment/](src/deployment/README.md), `src/deployment/k8s/`, [MS5 deployment](#ms5-deployment) |
| Scaling up and down, documented, with evidence | `kubectl scale` by hand, HPAs (CPU target 40 %, frontend 1–4 pods, api 1–3 pods), a load-test workflow that records replicas and autoscaler events | [MS5 scaling](#ms5-scaling), [SCALING_AND_HTTPS.md](src/deployment/SCALING_AND_HTTPS.md), `.github/workflows/scaling-demo.yml`, [scaling demo screenshot](docs/evidence/screenshots/ms5_k8s_scale_hpa_demo.png) |
| CI: unit tests of every container | job `test`: one job per container (pytest: unit + integration + system), frontend Vitest (59 tests) + 31 Playwright tests | `.github/workflows/ci.yml` |
| CI: integration tests against the exposed API on every PR | job `api-integration`: the api **image** serves a test snapshot, every public endpoint is called over HTTP | `tests/test_live_api.py`, `scripts/api_integration.sh` |
| CD: deploy to the cluster on merge to main | jobs `promote` (same image digest GHCR → Artifact Registry) and `deploy` (kubectl apply by digest → rollout → smoke test → rollback on failure) | `ci.yml`, `scripts/deploy_k8s.sh`, `scripts/promote_images.sh`, [CI run #92 screenshot](docs/evidence/screenshots/ms5_cd_promote_deploy_gke.png) |
| Coverage ≥ 70 % of API / backend code, gaps documented | gate `--cov-fail-under=70` on `api` + `rp_common`: **87 %**; every module's gaps listed | [docs/coverage.md](docs/coverage.md), [coverage screenshot](docs/evidence/screenshots/ms5_ci_coverage_api.png) |
| ML workflow: preprocessing, training, evaluation in the pipeline | Vertex AI pipeline `resolve-snapshot → preprocessing → topic-model → trends (LSTM + backtest) → validate` | `src/ml-workflow/pipeline.py` |
| Automated retraining on new data or code changes | GitHub Actions `Retrain`: weekly when the nightly runs brought new data, after every green CI run on main that changes ML code, or by hand | `.github/workflows/retrain.yml`, [MS5 ML workflow](#ms5-ml-workflow-retraining-and-the-validation-gate) |
| Only models above thresholds are deployed; metrics and thresholds documented | validation gate: six checks on precision@5, `trends/LATEST` (what the api serves) moves only if all pass | `src/trend-scoring/trends/validation.py`, `configs/pipeline.yaml` → `trends.validation` |

```mermaid
flowchart LR
  subgraph gh["GitHub Actions"]
    CI["CI: lint → build once → unit / integration / e2e tests"]
    CD["CD (main): promote → deploy → smoke → rollback"]
    RT["Retrain: new data · ML code change · by hand"]
  end
  subgraph gke["GKE Autopilot · namespace researchpulse"]
    ING["Ingress (HTTPS)<br/>+ LoadBalancer"] --> FE["frontend pods<br/>(HPA 1–4)"] --> API["api pods<br/>(HPA 1–3)"]
  end
  subgraph vertex["Vertex AI Pipelines"]
    P["preprocessing → topic-model → trends → <b>validate</b>"]
  end
  NIGHT["Nightly data run<br/>(Cloud Run Jobs)"] --> GCS[("GCS bucket<br/>snapshots + LATEST pointers")]
  CI --> CD -->|kubectl apply| gke
  RT --> P
  GCS <--> P
  P -->|"trends/LATEST moves<br/>only if the gate passes"| GCS
  GCS -->|"latest snapshot<br/>(checked every minute)"| API
  U(("users")) --> ING
```

### MS5 prerequisites and setup

| To … | You need |
|---|---|
| run the app locally on bundled data | Docker and [just](https://github.com/casey/just): `just demo` ([MS4 local quick start](#ms4-local-quick-start)) |
| run the tests and linters | [uv](https://docs.astral.sh/uv/), Node 20: `just test-local`, `just lint`, `just e2e` ([MS4 tests](#ms4-tests-and-coverage)) |
| deploy and operate the cluster | a GCP project with billing, `gcloud`, `kubectl` + `gke-gcloud-auth-plugin`, [Pulumi](https://www.pulumi.com/docs/install/) 3 with Python, and the project's `.env` (`just setup`: `GCP_PROJECT`, `GCP_REGION`, `GAR_REPO`, `DATA_BUCKET`, optional `VERTEX_PROJECT` / `VERTEX_REGION` / `VERTEX_A2`) |
| run the training pipeline | the MS3 setup: images in Artifact Registry (`just push-images` or CI's `promote`), `trainer-sa` (`just setup-vertex-project`), quota for A2 machines ([§2](#2-run-the-ml-pipeline-on-vertex-ai-pipelines)) |

### MS5 deployment

Full instructions: [src/deployment/README.md](src/deployment/README.md). In short:

```bash
# 1. infrastructure, once (~10 min): cluster, static IPs, service accounts, Workload Identity for pods and GitHub
cd src/deployment
pulumi login gs://<project>-pulumi-state && pulumi stack init dev
pulumi config set gcp:project $GCP_PROJECT && pulumi config set gcp:region $GCP_REGION
pulumi config set dataBucket $DATA_BUCKET
pulumi config set vertexProject $VERTEX_PROJECT   # only if Vertex AI runs in another project (retraining)
pulumi up
pulumi stack output                               # GCP_WIF_PROVIDER, GCP_DEPLOY_SA, app_url, ...

# 2. GitHub → Settings → Secrets and variables → Actions → Variables (no secrets: there is no key):
#    GCP_WIF_PROVIDER, GCP_DEPLOY_SA (from pulumi stack output), GCP_PROJECT, GCP_REGION, GAR_REPO, DATA_BUCKET

# 3. deploy: automatic on every merge to main (CI → promote → deploy). By hand, e.g. the first time or a rollback:
bash scripts/promote_images.sh <sha>              # only if CI has not promoted that commit
bash scripts/deploy_k8s.sh <sha>                  # apply by digest, wait for the rollout, smoke test, print the URL
kubectl -n researchpulse get deployments,pods,services,hpa,ingress
kubectl -n researchpulse rollout undo deployment/api   # or: bash scripts/deploy_k8s.sh <older sha>
```

HTTPS needs a global static IP, created once by a project owner, and a Google-managed certificate for
`<ip-with-dashes>.sslip.io`, which takes 15–60 min after the first deploy. Steps: [SCALING_AND_HTTPS.md](src/deployment/SCALING_AND_HTTPS.md).
Cost and teardown: about $3 per day for one api pod, one frontend pod and the load balancers. After the course, run
`kubectl delete namespace researchpulse` and then `pulumi destroy`.

### MS5 scaling

By hand, the commands the requirement asks for:

```bash
kubectl -n researchpulse get deploy,hpa                               # 1/1 each
kubectl -n researchpulse scale deployment/frontend --replicas=3       # scale up
kubectl -n researchpulse scale deployment/api --replicas=2
kubectl -n researchpulse get pods -w                                  # Pending -> Running -> Ready
hey -z 60s -c 20 "http://<app IP>/api/trends?limit=50"                # optional load while scaled up
kubectl -n researchpulse top pods
kubectl -n researchpulse scale deployment/frontend --replicas=1       # scale down
kubectl -n researchpulse scale deployment/api --replicas=1
kubectl -n researchpulse get events --sort-by=.lastTimestamp | grep -E 'ScalingReplicaSet|SuccessfulRescale'
```

The HPAs in `src/deployment/k8s/hpa.yaml` own the replica count: a manual `kubectl scale` holds for about a minute,
and then the autoscaler takes over again. For a longer manual demo, run `kubectl -n researchpulse delete hpa --all`
first; the next deploy puts the HPAs back.

Manual run on 2026-12-10 (frontend, whose pods start in seconds; an api pod waits minutes for Autopilot to add a
2-vCPU node): 1 → 3 replicas, all three `Running` within 15 s, then back to 1, with the `ScalingReplicaSet` events.
Full output: [docs/evidence/ms5_k8s_scale_manual.log](docs/evidence/ms5_k8s_scale_manual.log).

![kubectl scale by hand: frontend 1 -> 3 -> 1, pods Running, ScalingReplicaSet events](docs/evidence/screenshots/ms5_k8s_scale_manual.png)

Automatic scaling under load: run **Actions → Scaling demo → Run workflow**. It sends 50 clients for 300 s and then
watches a 480 s cool-down. The run summary records the replicas and CPU of every HPA every 15 s, the `hey` latency
summary and the `SuccessfulRescale` events. Evidence: Scaling demo runs #1 and #2 in the Actions tab. In run #2
(100 clients for 300 s) the api passed its 40 % target (52 % CPU), the HPA scaled it from 1 to 2 replicas, and back to 1
about 5 min after the load stopped. The second pod stayed `Pending` during the load while Autopilot added a node,
so the scale-up decision is visible but the extra pod did not get to serve traffic in this run:

![Scaling demo #2: HPA scales the api from 1 to 2 replicas and back](docs/evidence/screenshots/ms5_k8s_scale_hpa_demo.png)

### MS5 ML workflow: retraining and the validation gate

```
GitHub Actions "Retrain" ── weekly, if raw/LATEST != trends/LATEST (new nightly data the served model has not seen)
                         ├─ after a green CI run on main that changes src/{data-processor,model-training,trend-scoring,
                         │  shared,ml-workflow}/ or configs/pipeline.yaml (the images of that commit are in GAR)
                         └─ by hand (force, optional pinned snapshot id, or gate_override for a rejection demo)
        │  python src/ml-workflow/pipeline.py --wait --image-tag <sha>
        ▼
Vertex AI pipeline:  resolve-snapshot → preprocessing → topic-model → trends → validate
                                                                       │          │
                       writes trends/<sid>/ (ranking, backtest.json,   │          │ checks backtest.json, writes
                       LSTM weights) but NOT trends/LATEST ────────────┘          │ validation.json; if every check
                       (TRENDS_PROMOTE=0)                                         │ passes: trends/LATEST -> <sid>
                                                                                  ▼
                       api pods (GKE) and Cloud Run read trends/LATEST at most once a minute → new model live
                       gate failed → step exits 1 → pipeline and Retrain job red, ERROR log, served model unchanged
```

**Metric.** All checks use the backtest of the trends stage. It measures **precision@5** on held-out as-of dates:
the share of the 5 top-ranked topics that grew ≥ 1.3× in the following 7 days. The split is by time, with a 7-day
embargo. The checks and thresholds are in `configs/pipeline.yaml` → `trends.validation`. The last column shows the
values of the first model the gate promoted (2026-12-08): snapshot `20261208T033023Z-d46614` ([Retrain #2](https://github.com/jialingd/AC215_She-nonymous/actions/runs/48208983457)); the model served now came from Retrain #23 (see "Runs so far"). It replaced `20261201T033143Z-8e337e` (precision@5 0.681):

| Check | Passes when | Threshold | Retrain #2 |
|---|---|---|---|
| `primary_model` | the LSTM trained (a fallback ranking by the hand-made `rule_score` is never promoted) | `lstm` | lstm |
| `min_test_dates` | enough held-out as-of dates | ≥ 60 | 464 |
| `precision_at_5` | absolute quality floor | ≥ 0.60 | 0.695 |
| `lift_over_base_rate` | precision ÷ share of topics that grew (a random ranking scores 1) | ≥ 2.0 | 3.28 (base rate 0.212) |
| `beats_baselines` | margin over the best baseline in the same backtest (logreg, popularity, engagement, growth, z-score, rule score) | ≥ +0.02 | +0.099 (logreg 0.596) |
| `no_regression` | drop vs. the model served now (its own `backtest.json`) | ≤ 0.05 | −0.015 (0.695 vs 0.681 of the model it replaced: better, not worse) |

We set the floor at 0.60, about the level of our best non-LSTM model (logreg 0.60). It sits well below the
LSTM's results across seeds, runs and data snapshots (0.68–0.73: Experiments 2c and 5, the December runs), so normal retraining noise does not block a deploy, while a
broken model does. For example, a broken model would be one that trained on a gap in the data, that fell back to
`rule_score` (0.08), or that does no better than chance.

Where the result is recorded:

- `trends/<sid>/validation.json` in the bucket: every check with its value, threshold and note.
- `metrics.validation` in the trends manifest.
- An ERROR line `validation gate FAILED ...` in Cloud Logging (alert policies: `scripts/setup_alerts.sh`).
- The Retrain job's summary page in the Actions tab, which shows the decision and `validation.json`.

Runs so far (Actions → Retrain; the decision line and `validation.json` are on each run's summary page):

- **Passed and promoted:** [Retrain #2](https://github.com/jialingd/AC215_She-nonymous/actions/runs/48208983457) ([screenshot](docs/evidence/screenshots/ms5_retrain2_gate_passed.png)), started by CI after the merge of #19 ("ML code changed"), trained
  `20261208T033023Z-d46614`. All six checks passed and `trends/LATEST` moved to it; the live app served it until Retrain #8.
- **Passed and promoted, new data:** [Retrain #8](https://github.com/jialingd/AC215_She-nonymous/actions/runs/48657900137)
  ([decision](docs/evidence/screenshots/ms5_retrain8_new_data.png), [validation.json](docs/evidence/screenshots/ms5_retrain8_validation.png)),
  started by hand without `force`, so it took the same decision as the weekly schedule: "new data: raw
  `20261210T033016Z-79aeb6`, served `20261208T033023Z-d46614`". It trained `20261210T033016Z-79aeb6` (precision@5
  0.710, lift 3.32, +0.088 over logreg, no_regression −0.014); all six checks passed and the live app served this snapshot
  (data until 2026-12-03) until Retrain #14.
- **Passed, code change:** [Retrain #9](https://github.com/jialingd/AC215_She-nonymous/actions/runs/48672770896),
  started by CI after the merge of #21 ("ML code changed"), on the same data: precision@5 0.700, all six checks passed.
- **Rejected (gate demo):** [Retrain #10](https://github.com/jialingd/AC215_She-nonymous/actions/runs/48680750357)
  ([run](docs/evidence/screenshots/ms5_retrain10_gate_rejected.png), [failure e-mail](docs/evidence/screenshots/ms5_retrain10_failure_email.png),
  [validation.json](docs/evidence/ms5_retrain10_validation.json)), started by hand with `gate_override`
  `min_precision=0.9`: the model reached precision@5 0.677, so `precision_at_5` failed (`passed: false`,
  `overridden: ["min_precision"]`), the validate step exited 1, the run is red and GitHub e-mailed the team.
  `trends/LATEST` did not move.
- **Passed and promoted, code change and new data:** [Retrain #14](https://github.com/jialingd/AC215_She-nonymous/actions/runs/48724882503),
  started by CI after the merge of #23 ("ML code changed": `src/ml-workflow/pipeline.py`, `src/shared/rp_common/rerun.py`).
  The nightly run had brought new data (raw `20261211T033011Z-497cce`, served `20261210T033016Z-79aeb6`), so it trained
  `20261211T033011Z-497cce` (precision@5 0.703, lift 3.36, +0.091 over logreg 0.612, no_regression −0.003, 466 test
  dates); all six checks passed and the live app served it (data until 2026-12-04) until Retrain #16.
- **Passed and promoted, code change and new data:** [Retrain #16](https://github.com/jialingd/AC215_She-nonymous/actions/runs/49029377927),
  started by CI after the merge of #25 ("ML code changed": `configs/pipeline.yaml`, preprocessing, topic_model,
  trends). It trained `20261212T033017Z-ae6a3e` (precision@5 0.697, lift 3.31, +0.121 over logreg 0.576,
  no_regression +0.006 vs. 0.703 of the served model, 466 test dates); all six checks passed and `trends/LATEST` moved to it.
- **Passed and promoted, code change:** [Retrain #19](https://github.com/jialingd/AC215_She-nonymous/actions/runs/49199774730),
  started by CI after the merge of #27 ("ML code changed": `trends/hot.py`, `trends/hot_fresh.py`, `trends/main.py`,
  `configs/pipeline.yaml`). The served model was then `20261213T065504Z-9b9fdd` (precision@5 0.712); the run re-trained
  on the same raw data under the fresh id `20261213T065504Z-9b9fdd-r20261214024153` (precision@5 0.704, lift 3.39,
  +0.101 over logreg 0.603, no_regression +0.008, 466 test dates). All six checks passed and the live app served this
  snapshot (data until 2026-12-06) until Retrain #23.
- **Passed and promoted, weekly schedule, new data (served now):** [Retrain #23](https://github.com/jialingd/AC215_She-nonymous/actions/runs/49480735592),
  started by the weekly schedule, with nobody involved: "new data: raw `20261215T033015Z-3c0ed2`, served
  `20261213T065504Z-9b9fdd-r20261214024153`". It trained `20261215T033015Z-3c0ed2` (precision@5 0.681, lift 3.27,
  +0.086 over logreg 0.595, no_regression +0.023 vs. 0.704 of the served model, 467 test dates); all six checks passed
  and the live app serves this snapshot (data until 2026-12-08; check with
  `curl https://136-82-142-208.sslip.io/health` → `trends_snapshot`).
- **Skipped:** Retrain #5–#7, #13, #15, #17, #20–#22 and #24, started by CI runs on main that changed only docs,
  evidence, frontend or deployment files (decision: "no ML code change"). Retrain #11, #12 and #18 did not start the
  job (Retrain runs only after a green CI run on main).

Locally (`just run`), the trends stage runs the same gate before it moves `LATEST`. A failure there logs an ERROR
and keeps the old ranking, but the stack still starts.

```bash
# by hand: the same pipeline the Retrain workflow runs
just push-images && just pipeline-vertex --wait        # newest data; exit code 1 if the gate fails
just pipeline-vertex --snapshot-id <sid> --wait        # re-run an exact data version
# or: Actions → Retrain → Run workflow (force: true)
# rejection demo: Actions → Retrain → Run workflow, gate_override "min_precision=0.9" → red run, passed: false
gcloud storage cat $DATA_BUCKET/trends/<sid>/validation.json
cd src/trend-scoring && uv run --locked --with pytest pytest tests/test_validation.py -q   # gate unit tests
```

One-time setup for the Retrain workflow: run `pulumi up` again. It gives the deployer account
`roles/aiplatform.user` in the Vertex AI project and `roles/iam.serviceAccountUser` on `trainer-sa`.

### MS5 evidence

| Screenshot | Shows |
|---|---|
| [ms5_k8s_scale_manual.png](docs/evidence/screenshots/ms5_k8s_scale_manual.png) | `kubectl scale` by hand on 2026-12-10: frontend 1 → 3 → 1, pods Running, `ScalingReplicaSet` events (output of [ms5_k8s_scale_manual.log](docs/evidence/ms5_k8s_scale_manual.log)) |
| [ms5_k8s_scale_hpa_demo.png](docs/evidence/screenshots/ms5_k8s_scale_hpa_demo.png) | Scaling demo #2: load test, HPA scales the api 1 → 2 → 1, autoscaler events |
| [ms5_gke_workloads.png](docs/evidence/screenshots/ms5_gke_workloads.png) | Cloud Console → Kubernetes Engine → Workloads: Deployments `api` and `frontend` OK, Autopilot-managed |
| [ms5_gke_ingress.png](docs/evidence/screenshots/ms5_gke_ingress.png) | Cloud Console → Gateways, Services & Ingress: Ingress `frontend` OK, external HTTP(S) load balancer on 136.82.142.208 (the HTTPS app) |
| [ms5_cd_promote_deploy_gke.png](docs/evidence/screenshots/ms5_cd_promote_deploy_gke.png) | CI run #92 on main: lint → build → tests / e2e / API integration → promote → deploy to GKE, and the deploy job's `kubectl get` output |
| [ms5_retrain2_gate_passed.png](docs/evidence/screenshots/ms5_retrain2_gate_passed.png) | Retrain #2: decision "ML code changed", `validation.json` with all six checks passed |
| [ms5_retrain8_new_data.png](docs/evidence/screenshots/ms5_retrain8_new_data.png) | Retrain #8, started without `force`: decision "new data" (raw 12-10 vs served 12-08), trained snapshot = served snapshot |
| [ms5_retrain8_validation.png](docs/evidence/screenshots/ms5_retrain8_validation.png) | Retrain #8 `validation.json`: passed, precision@5 0.7097 |
| [ms5_retrain10_gate_rejected.png](docs/evidence/screenshots/ms5_retrain10_gate_rejected.png) | Retrain #10, the gate demo: red run, decision "gate demo, thresholds overridden: min_precision=0.9" ([validation.json](docs/evidence/ms5_retrain10_validation.json): `passed: false`, precision@5 0.677 < 0.9) |
| [ms5_retrain10_failure_email.png](docs/evidence/screenshots/ms5_retrain10_failure_email.png) | the GitHub e-mail for the failed Retrain run (the team is notified when the gate rejects a model) |
| [ms5_ci_coverage_api.png](docs/evidence/screenshots/ms5_ci_coverage_api.png) | coverage of `api` + `rp_common` in CI: 87 % (gate 70 %) |
| [ms5_app_01_emerging_trends_hot_right_now.png](docs/evidence/screenshots/ms5_app_01_emerging_trends_hot_right_now.png) | the app after 2026-12-12: Emerging trends with the new cards and the "Hot right now" list (local run on real data, see [app_design.md §1.5](docs/app_design.md#15-screenshots-of-the-app-after-2026-12-12-ms5)) |
| [ms5_app_02_emerging_trends_dark.png](docs/evidence/screenshots/ms5_app_02_emerging_trends_dark.png) | the same screen in dark mode |
| [ms5_app_03_topic_explanation.png](docs/evidence/screenshots/ms5_app_03_topic_explanation.png) | topic page: growth curve, the precomputed Gemini explanation with cited papers, related topics |
| [ms5_app_04_about_model.png](docs/evidence/screenshots/ms5_app_04_about_model.png) · [ms5_app_05_about_sources_dark.png](docs/evidence/screenshots/ms5_app_05_about_sources_dark.png) | "About the data" pages opened from the footer: Model (light), Sources (dark) |

### MS5 usage

- **In Claude (MCP):** add `https://136-82-142-208.sslip.io/mcp` as a custom connector (Settings → Connectors), then ask
  "What is rising in ML this week?" in your own chat. Six read-only tools, the same data as the app: [docs/mcp.md](docs/mcp.md).
- **App:** the GKE deployment is at `http://34.75.247.35`, and over HTTPS at `https://136-82-142-208.sslip.io`
  (see `kubectl -n researchpulse get ingress frontend`). The Cloud Run deployment from MS3 stays up at the URLs at
  the top of this README. The app has five screens: a dashboard of emerging topics, a topic page with a
  Gemini explanation and paper evidence, "For you" (personas and a watchlist; called researcher view until
  2026-12-12), evidence search and "explore a term". An assistant is available on every page.
- **What changed in the app on 2026-12-12** ([design](docs/app_design.md#1-user-interface),
  [screenshots](#ms5-evidence)): a new look with a dark mode (follows the computer's setting, switch at the top
  right); **Hot right now** on the right of the dashboard cards, the topics Hacker News discussed in the last
  7 days of data (`GET /api/hot`, written by the trends stage); **Hot articles** on the right of For you, Hugging
  Face's own trending community articles (`GET /api/hot/hf-trending`); and four "About the data" pages behind the
  footer (model, ranking, snapshot, sources) instead of a technical line under the title.
- **Hot right now, once a day** (2026-12-13): the list was 7 to 14 days old, because it was built from the
  warehouse (a post enters it 7 days after it was written) and only at a retrain. Now every nightly run also fetches
  the last 8 days of Hacker News stories and Hugging Face articles with today's points (`fresh/<id>/`,
  `ingestion/fresh.py`) and scores them against the topics of the served model (`python -m trends.hot_fresh` →
  `hot/<id>/hot.json`); the api serves that list when it is newer. By hand: `just hot-fresh`. Details:
  [src/trend-scoring/README.md](src/trend-scoring/README.md#the-hot-list-once-a-day).
  **In production since 2026-12-14:** the nightly workflow runs three Cloud Run Jobs (ingestion → preprocessing →
  `researchpulse-hot`, images `9ef7cad`). Its first run (04:17 UTC) scored 506 Hacker News stories and 27 Hugging
  Face articles of the last 7 days into 30 topics, and the app showed the list within 5 minutes. The list's
  subtitle says how fresh it is ("Most discussed on Hacker News in the last 7 days. Updated 3 hours ago."). The
  same nightly image also runs the Hugging Face articles collector (`hf_articles`).
- **2026-12-13, colour and motion.** On the topic page two colours carry a meaning: orange is discussion (Hacker
  News, Hugging Face), blue is papers (growth curve, sources, communities, paper titles, citations); keywords are
  small boxed tags. The data draws itself: a card's curve is drawn and its forecast counts up when it scrolls into
  view, the bars of the growth curve rise; screens fade in and their blocks rise into place. The page answers the
  pointer: the growth curve reads out the week under it, and a citation `[n]` lights up the paper it cites. None of
  it runs for a visitor who set "reduce motion" ([design](docs/app_design.md#16-colour-and-motion-2026-12-13)).
- **QR code** for the HTTPS app:

  ![QR](docs/evidence/qr_app.png)
- **API:** the same endpoints behind both deployments ([§4](#4-use-the-api-endpoints-and-example-calls)), for
  example:

```bash
APP=http://34.75.247.35                       # the frontend proxies /api, /docs and /health to the api
curl -s $APP/health
curl -s "$APP/api/trends?limit=3" | python3 -m json.tool | head -30
curl -s "$APP/api/meta" | python3 -c "import json,sys; m=json.load(sys.stdin); print(m['freshness'])"
curl -s "$APP/api/search?q=diffusion+language+models&k=3"
```

### MS5 known issues and limitations

- **Earlier feedback on the API's service account and configuration: fixed on GKE, not on Cloud Run.** The feedback
  was that the public API ran as a service account with broad rights, and that production settings came from the
  deployer's local `.env` (a redeploy on 2026-11-11 broke Gemini that way). The MS5 production deployment on GKE
  addresses both: the api runs as its own least-privilege account `researchpulse-api-gke` through Workload Identity
  (bucket read, Vertex AI, Service Usage; `src/deployment/__main__.py`), and its settings come from the k8s manifests
  and the repository's Actions variables. The MS3 Cloud Run deployment is still up and was not migrated: its api runs
  as `data-service-account` (shared with the data pipeline), and `just deploy-api` still reads its settings from the
  deployer's local `.env`. A dedicated Cloud Run account (`api-sa`) exists but was never switched on. The Cloud Run
  api is public on purpose (`allUsers` → `run.invoker`): it is the read-only API the MS3 frontend calls, and the
  watchlist write endpoint is off (`WATCHLIST_WRITE` unset). It also runs an older image than GKE: features added
  since, such as the hot lists (`/api/hot` answers 404 there), exist only in the GKE app.
- **No custom domain.** The plain-HTTP address is a bare IP, and HTTPS uses an `sslip.io` name with a managed
  certificate. A new global IP needs a new certificate, which takes 15–60 min.
- **Slow scale-up.** A new api pod downloads the latest snapshot before it is ready (10–60 s). Scaling up is not
  instant, so the api HPA waits 5 min before it removes pods.
- **One process per api pod.** Each api pod runs one uvicorn process, which uses at most about half of its 2 vCPU.
  That is why the HPA target is 40 % CPU and not the usual 60–80 %.
- **Manual scaling is temporary.** While the HPAs exist, a `kubectl scale` holds only until the autoscaler next acts
  (see [MS5 scaling](#ms5-scaling)).
- **Retraining takes about 50 min.** The pipeline runs on E2 / N1 CPU machines in the project that has Vertex AI
  training quota (`VERTEX_PROJECT`, `VERTEX_A2=none`: the defaults in `retrain.yml`); there is no A100 quota.
- **Re-runs on unchanged data get a fresh snapshot id (fixed after Retrain #10).** Every stage names its output after
  the raw snapshot, and topic_model / trends write their folders before the gate runs. Until 2026-12-11 a run on the
  served model's raw data (a forced run, a code-change run on the same day, the gate demo) wrote into the served
  snapshot's folders, even when the gate then failed; Retrain #10 did that, and the served files were restored from the
  bucket's soft delete. Now the resolve-snapshot step (`rp_common/rerun.py`) gives such a run the id
  `<raw sid>-r<UTC timestamp>` and copies the raw snapshot under it (raw/LATEST does not move), so a re-run writes only
  new folders and the served model changes only if the validate step promotes it.
- **`no_regression` is approximate.** It compares two backtests whose test periods differ by the new data. The
  absolute floor and the baseline margin do not have this problem.
- **The topic model is not gated.** It moves `topics/LATEST` before the gate runs. The api reads topics by the trends
  snapshot id, so a failed gate still serves a consistent pair. Topic ids are not stable across runs, which is why
  the LSTM is retrained on every run.
- **Lower test coverage outside the API.** Coverage is lower for the pipeline containers (topic_model 14 %,
  preprocessing 46 %) because their batch entry points are checked by real pipeline runs, not by unit tests
  ([docs/coverage.md](docs/coverage.md)).
- **Data and service limits.** Data lags 7 days, and engagement is final only after 30 days. Without Gemini quota,
  explanations and the assistant fall back to template answers. The public watchlist is read-only.
- **Two steps are still by hand after a new model is promoted.** (1) The explanations of the top 50 topics are
  precomputed per trends snapshot (`just precompute-explanations`, about 6 min). Until that runs for the new
  snapshot, the first click on "why is it rising" for each topic calls Gemini live (6–8 s instead of well under a
  second). (2) The daily hot list is scored against the topics of one model, so after a promotion the app shows the
  new snapshot's own list (a week old) until the next nightly run, or until `just nightly-run` / `just hot-fresh`.
  It happened after Retrain #23 on 2026-12-15. A by-hand run on the same night's feed is not enough on its own: the
  daily list is stored under the feed's id, and the api reads `hot/LATEST` again only when that id changes
  (`api/hot.py`, `fresh_payload`), so the api pods keep the list scored against the old model. After such a run,
  restart them: `kubectl -n researchpulse rollout restart deployment/api` (rolling, no downtime). Fix for later: the
  api should also re-read the list when the cached one belongs to another trends snapshot, and Retrain should run the
  `researchpulse-hot` job after a promotion.
- **The daily hot list uses the topics of the last retrain.** A subject that appeared since then is listed inside
  the closest older topic until the next retrain. Its labels come from one week of titles and are rougher than the
  forecast's labels ("trying / kyc / calls"); the two stories under each topic say what it is about.
- **A deploy needs room for one more pod.** The rollout starts the new pod before it stops the old one. On
  2026-12-14 the cluster's node was full and the autoscaler could not add one ("GCE quota exceeded" in us-east1),
  so the Deploy job of CI #110 timed out after 10 min and rolled back by itself. The app stayed up on the previous
  version, and a re-run of the job passed.
- **`docker compose up <service>` also runs that service's dependencies.** `frontend` depends on `api`, which
  depends on the pipeline stages. With `DATA_BUCKET` set in `.env`, starting the frontend therefore runs the whole
  pipeline against the shared bucket and can move `LATEST`. It happened twice from a laptop, on 2026-12-12 and
  2026-12-13: both runs passed the trends stage's own six checks and were served in turn, which is how
  `20261213T065504Z-9b9fdd` became the served model before Retrain #19. For a local preview of the app only, use
  `docker compose up -d --build --no-deps api frontend`.
- **Redeploying the nightly jobs needs project Owner.** `just deploy-nightly` grants IAM roles to the jobs' service
  account, which needs `setIamPolicy`; an account with `roles/editor` + `roles/run.admin` stops at that step before
  anything is deployed.

## Milestone 4

MS4 makes the project **deployment-ready**: the whole application runs locally with one command, and every push and
pull request is built, linted and tested automatically by GitHub Actions. On the product side the frontend moved to
**React**, and the app gained an **assistant** (a chat that uses the api as tools), **post search** for any term, and a
**warm-up** for Cloud Run cold starts. On the data side, every source is now collected **7 days after posting
instead of 30** (HN points / comments are fetched again at 30 days), so the ranking is 23 days fresher with no measurable
loss of precision in our backtest ([Experiment 5](docs/experiments.md#experiment-5-ms5-count-lag-7--14--30-days)). Continuous deployment (deploy-on-merge) is part of MS5, so the CI
pipeline has no deploy job: on 2026-11-30 the images of commit `3a3a320` were pushed and deployed by hand
(`just push-images`, the two nightly Cloud Run Jobs, `just pipeline-vertex`, `just deploy-api`, `just deploy-frontend`),
so the app on Cloud Run is the MS4 version and the nightly jobs collect at the 7-day lag. Since 2026-12-01 the
retrieval encoder fine-tuned in MS3 is served as well: the paper index and the api's queries use the fine-tuned MiniLM
(ONNX), which finds the right paper at rank 1 for 41.4 % of `/explain`-style queries instead of 31.9 %
([Experiment 4](docs/experiments.md#ms5-serving-the-fine-tuned-encoder-2026-11-30)); api images `de12fde`, index `rag/20261201T053000Z-mlft01`.

### MS4 at a glance: requirement → where

| MS4 requirement | What we built | Where |
|---|---|---|
| App design document | wireframes and primary user flows, solution and technical architecture, data flow diagram, sequence diagrams, API contract, code organization | [docs/app_design.md](docs/app_design.md) (details: [architecture.md](docs/architecture.md), [mockup.md](docs/mockup.md)) |
| APIs | FastAPI: the 7 MS3 endpoints plus `POST /api/chat` (streamed), `GET /api/posts/search`, `GET /api/warmup`; Swagger at `/docs` | `src/api-service/`, [§4](#4-use-the-api-endpoints-and-example-calls), [API contract](docs/app_design.md#6-api-contract) |
| Frontend connected to the API | React app with five screens (dashboard → topic detail with the Gemini explanation → researcher view, evidence search, explore a term) and the assistant on every page; loading, error and empty states on every screen | `src/frontend-app/` ([README](src/frontend-app/README.md)) |
| Frontend ↔ API end to end | screenshots of the running app | [docs/app_design.md §1.4](docs/app_design.md#14-screenshots-of-the-running-app-ms4), `docs/evidence/screenshots/ms4_*.png` |
| Containerized, one command | **`just demo`**: anyone who clones the repo, no bucket, credentials or `.env`: chromadb + api + frontend on a bundled snapshot (`demo/data/`, 7 MB), the paper index built on first start. `just run` (= `docker compose up --build`): the full pipeline on the team's shared bucket | `docker-compose.demo.yml`, `docker-compose.yml`, [MS4 local quick start](#ms4-local-quick-start) |
| CI: build | every image is built with `docker compose build` on every push / PR | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) (job `build`) |
| CI: lint | ruff (Python, whole repo), ESLint 9 with the react and react-hooks rules, Vitest unit tests for the frontend | `ruff.toml`, `src/frontend-app/eslint.config.mjs`, job `lint` |
| CI: tests | unit + integration + system tests of every container, KFP compile test, 16 frontend end-to-end tests in a real browser (Playwright) | jobs `test`, `test-ml-workflow`, `e2e` |
| Coverage ≥ 50 % | pytest-cov on every container; the requirement's 50 % applies to the API / backend code, and the api job fails below it (api: 91 %; other containers in CI run #60: rag 79 %, embedding_tuner 67 %, trends 66 %, ingestion 64 %, preprocessing 46 %, topic_model 14 %) | `.coveragerc`, job `test` (summary table on each run) |
| Test documentation | tools, test types, how to run them locally | [MS4 tests](#ms4-tests-and-coverage) |

### Changes from Milestone 3

| Area | Change | Where |
|---|---|---|
| CI | GitHub Actions workflow on every push and pull request: lint → build images + run tests, coverage report per container, test and coverage reports uploaded as run artifacts | `.github/workflows/ci.yml` |
| Lint | ruff for all Python code (pyflakes, pycodestyle errors, import order); ESLint 9 with react and react-hooks rules for the frontend | `ruff.toml`, `src/frontend-app/{package.json,eslint.config.mjs}` |
| Coverage | pytest-cov with a shared config; 50 % gate on the api | `.coveragerc`, `just cov` |
| Frontend | rewritten in React 18 + React Router + Recharts, built with Vite into static files that nginx serves (multi-stage Dockerfile); the deployment did not change | `src/frontend-app/` |
| Assistant | chat widget on every page; Gemini calls four read-only api functions as tools (at most 4 rounds), the answer streams over Server-Sent Events; a rule-based fallback without an LLM | `src/api-service/api/chat.py`, `src/frontend-app/src/chat/`, [docs/assistant.md](docs/assistant.md) |
| Post search | any term → weekly mention curve over every warehouse post, reusing the topic model's embeddings (semantic + exact-phrase match) | `src/api-service/api/post_search.py`, screen `#/explore`, [docs/post_search.md](docs/post_search.md) |
| Cold starts | the first request starts a background warm-up (parallel, chunked downloads); requests wait for the step they need instead of loading it twice; `--cpu-boost` | `src/api-service/api/warmup.py`, [docs/cold_start.md](docs/cold_start.md) |
| Frontend tests | Vitest unit tests (`src/lib/*.test.js`) and 16 Playwright tests in Chromium against the real api (on the test snapshot) behind the real frontend image: main flow, navigation, explore, assistant, loading / error / empty states | `src/frontend-app/e2e/`, `scripts/e2e.sh`, `just e2e` |
| Data lag | every source is collected **7 days** after posting instead of 30: which stories exist, and so every count (volume, authors, share, per-source counts), is final on the posting day. Only HN points / comments keep growing, so a second pass fetches them again at 30 days and updates the stories already in the warehouse (`hackernews_engagement.jsonl`); the models read engagement only once it is final (the last 23 days are masked). Backtest (a feature ablation on one fixed snapshot, 3 LSTM seeds): LSTM precision@5 0.705 (lag 30) vs **0.709** (lag 7), within the seed spread; logreg 0.583 → 0.605 with and without its embargo. Not simulated: the post set at T-7 (thresholds, tiers, sampling), to be measured after the switch. Deployed 2026-11-30 (images `3a3a320`): the first nightly run caught up the 23 days between the lags (data until 2026-11-23, 23 days waiting for the 30-day refresh) and the retrained ranking (`trends-lstm-v0.6`, snapshot `20261130T213629Z-2b0a21`) is served | `configs/pipeline.yaml`, `src/data-collector/ingestion/sources/hackernews.py` (`refresh_engagement`), `src/data-processor/preprocessing/main.py`, `src/trend-scoring/trends/main.py`, [Experiment 5](docs/experiments.md#experiment-5-ms5-count-lag-7--14--30-days), [evidence](docs/evidence/lag_ablation_20261116T033031Z-81340a/) |
| Retrieval encoder | the MiniLM fine-tuned in MS3 is served: exported to ONNX (`models/embedding/<sid>/onnx/`, parity with PyTorch: cosine 1.000000), the rag index is built with it (collection named after the model version) and the api embeds `/explain` and `/api/search` queries with the model the rag manifest names, baked into the api image; topic model and post search keep the base model. Held-out papers queried with author keywords in the `/explain` question: recall@1 0.319 → **0.414**, recall@10 0.620 → 0.688. Deployed 2026-12-01; `just demo` keeps the base model (`RAG_EMBEDDING_MODEL`) because the export lives in the team bucket | `src/embedding-tuner/embtune/main.py` (`export_onnx`), `src/shared/rp_common/embeddings.py`, `src/rag-indexer/rag/main.py`, `src/api-service/api/main.py`, `scripts/stage_models.py`, [Experiment 4](docs/experiments.md#ms5-serving-the-fine-tuned-encoder-2026-11-30) |
| Demo | `just demo`: the app on a bundled 7 MB snapshot with no bucket, credentials or `.env` (see [MS4 local quick start](#ms4-local-quick-start)) | `docker-compose.demo.yml`, `scripts/demo.sh`, `demo/data/` |
| Design document | MS4 application design document | [docs/app_design.md](docs/app_design.md) |
| justfile | `just lint`, `just lint-fix`, `just cov`, `just e2e`, `just lag-ablation <sid>`, `just demo` / `demo-stop` / `demo-reset`, `just export-embedding-onnx <sid>`, `just stage-models` | `justfile` |

### CI pipeline

```
push / pull request
        │
        ▼
      lint ─────────┬──► build             (7 jobs in parallel: ingestion, preprocessing, topic_model, trends, rag, api, frontend)
 (ruff, ESLint,     │
  Vitest)           ├──► test              (7 jobs in parallel, one per container: pytest + coverage; api must reach 50 %)
                    │
                    ├──► test-ml-workflow  (the Vertex AI pipeline compiles)
                    │
                    └──► e2e               (api + frontend image on the test snapshot, Playwright in Chromium)
```

| Job | What it runs | Fails when |
|---|---|---|
| `lint` | `ruff check .` (rules in `ruff.toml`); in `src/frontend-app`: `eslint .` and `npm run test:unit` (Vitest) | any ruff finding, any ESLint error (unused variables are warnings only), any Vitest failure |
| `build` | `docker compose build <service>` with `.env` copied from `.env.example` | a Dockerfile or `uv sync --locked` fails |
| `test` | `uv run --locked --with pytest --with pytest-cov pytest tests --cov=<package>` in each container's folder, same venv as `just test-local` | a test fails, or the api's coverage is below 50 % |
| `test-ml-workflow` | `pytest` in `src/ml-workflow` | the KFP pipeline does not compile |
| `e2e` | `scripts/e2e.sh`: test snapshot → api (uvicorn) → frontend image (nginx) → Playwright in Chromium; HTML report attached to the run | a browser test fails, or the api / frontend does not start |

A run takes about 3 minutes. Results: the [Actions tab](https://github.com/jialingd/AC215_She-nonymous/actions) of the repository. Each run's summary page
shows one coverage table per container; `coverage.xml`, `junit.xml` and the Playwright report are attached to the run
as artifacts. Screenshots of a run: [`docs/evidence/screenshots/ms4_ci_run.png`](docs/evidence/screenshots/ms4_ci_run.png)
(all jobs green) and [`ms4_ci_coverage.png`](docs/evidence/screenshots/ms4_ci_coverage.png) (coverage summary).

**CI run, all jobs green**

![CI run, all jobs green](docs/evidence/screenshots/ms4_ci_run.png)

**Coverage summary**

![Coverage summary](docs/evidence/screenshots/ms4_ci_coverage.png)

CI needs no secrets: the tests never reach the GCS bucket or Gemini (they build a tiny snapshot in a temporary
folder and use a stand-in for the bucket and the LLM), and the images are built from `.env.example`.

### MS4 tests and coverage

**Tools:** pytest (all Python containers), pytest-cov / coverage.py (coverage), FastAPI's `TestClient` (api
integration and system tests), Vitest (frontend unit tests), Playwright (frontend end-to-end tests in Chromium),
ruff and ESLint (lint), `scripts/smoke_test.sh` (curl checks against a running stack).

| Type | What | Example |
|---|---|---|
| unit | one function on in-memory inputs, in every container and in the frontend | label construction, confidence scaling, text cleaning, author hashing; the collectors' HTTP clients against a fake API (`test_*_http.py`); `format.test.js`, `chat.test.js`, `HotRail.test.jsx`, `About.test.jsx` |
| integration | several parts together: files on disk, a bucket stand-in, the embedded Chroma index | rag export → api opens the embedded index |
| system | the REST API over a full tiny snapshot, following the user flows | dashboard → topic detail → explain → watchlist; post search; the assistant's tool loop |
| pipeline | the KFP pipeline compiles | `src/ml-workflow` |
| smoke | every endpoint of the running stack + the app + the app→api proxy | `just smoke`, `just smoke-cloud` |
| e2e (frontend) | a real browser through the frontend container and the real api on the test snapshot (16 tests in MS4, 31 since 2026-12-13): dashboard, dashboard → topic → explanation → back, For you (the former researcher view) and search, explore a term, the assistant, the two hot lists, the footer pages, light / dark, what moves (and that nothing does with reduced motion), loading / error / empty states (error and empty answers are injected in the browser) | `just e2e` (`src/frontend-app/e2e/app.spec.mjs`) |

Coverage from CI run #23 (commit `c6e292f`; gate: 50 % on the api):

| Package | Coverage |
|---|---|
| api (total) | 91 % (`main.py` 92 %, `chat.py` 87 %, `post_search.py` 96 %, `warmup.py` 92 %) |
| ingestion | 54 % |
| preprocessing | 44 % |

The full table for every container is on each CI run's summary page. Ingestion and preprocessing are lower because
their network code (Algolia, arXiv, Hugging Face) is deliberately not called in unit tests.

Run them yourself:

```bash
just lint            # ruff + ESLint (needs uv and Node 20)
just lint-fix        # let ruff / ESLint fix what they can
just test-local      # all unit / integration / system tests, each container in its own uv venv
just test            # the same tests inside the Docker images
just cov             # api tests with the coverage report (fails below 50 %)
just test -m system  # only the system tests
just smoke           # smoke test against the stack started by `just run`
just e2e             # frontend end-to-end tests: api + frontend container on the test snapshot + Playwright (docker, Node 20)
cd src/frontend-app && npm install && npm run test:unit   # frontend unit tests (Vitest)

# one container by hand, with coverage
cd src/api-service
uv run --locked --with pytest --with pytest-cov pytest tests --cov=api --cov-config=../../.coveragerc --cov-report=term-missing
```

### MS4 local quick start

**Anyone (TF, reviewers): one command, nothing to configure.** Needs Docker and [`just`](https://just.systems) only.

```bash
git clone <repo> researchpulse && cd researchpulse && git checkout milestone4
just demo      # ONE command: builds the images, indexes the papers once, starts chromadb + api + frontend
```

`just demo` (`docker-compose.demo.yml`, `scripts/demo.sh`) reads no `.env`, sets no bucket and mounts no credentials, so
it works on any machine and never touches the team's data. It serves a bundled snapshot, `demo/data/` (7 MB, built
by `scripts/make_demo_snapshot.py` from the snapshot served on 2026-11-30): the full ranking of 407 topics with their
daily series and related topics, the "Hot right now" list for the same as-of date (added 2026-12-12, see
`demo/data/README.md`), and a sample of 22,358 of the 311,883 posts (per topic the representative posts,
the 10 newest and up to 40 more). Post search uses exact-phrase matching (no post embeddings in the bundle), the
paper index uses the base MiniLM (`RAG_EMBEDDING_MODEL`: the fine-tuned encoder is read from the team bucket), and
the paper index is built from `data/kb/raw/` on the first start: about 10 minutes on a laptop (building the images,
then embedding the 41,631 paper chunks, ~6-7 min; MiniLM is downloaded once from Hugging Face). Keep the computer
awake during the first start, a sleeping laptop pauses it. `just demo-stop` stops the demo and the next `just demo`
starts in about a minute; `just demo-reset` deletes the demo's data and index.

**Team members with access to the shared bucket: the full pipeline.**

```bash
gcloud auth application-default login   # once, with an account that can read and write the team bucket
just setup     # creates .env from .env.example and secrets/
just run       # builds all images, runs the pipeline on the bucket, starts chromadb + api + frontend
```

`just run` reads **and writes** `DATA_BUCKET`: it collects new data and moves the `LATEST` pointers that the deployed
app on Cloud Run serves. Without access to the bucket it stops at the first stage; use `just demo` instead.

| Component | Local URL |
|---|---|
| Web app | http://localhost:8080 |
| API (Swagger) | http://localhost:8000/docs |
| ChromaDB | http://localhost:8001/api/v2/heartbeat |

`just app` starts only chromadb + api + frontend on data that is already there; `just stop` stops everything. In both
`just demo` and `just run`, without a Gemini key the explanation and the assistant answer from templates ("basic mode
(no LLM)"); `export GEMINI_API_KEY=...` before `just demo` turns on real answers.

**Notes.** Without `just`, `bash scripts/demo.sh` does the same as `just demo`. Both stacks publish ports 8000, 8001
and 8080: if a start fails with `port is already allocated`, stop the other stack first (`just demo-stop`, `just stop`,
or `docker compose down` in the other clone). A first `just run` from a fresh clone takes about **1.5 hours** on a
laptop (measured 2026-12-01: images ~5 min, preprocessing ~1.5 min, topic_model ~22 min, trends ~40 min, rag ~24 min);
follow it with `just logs` and keep the computer awake.

### Next steps (MS5)

- **Hugging Face articles / blog as a data source** (posts with platform `hf_article`): a discussion signal next to
  Hacker News, and more evidence for the RAG index.
- **Two rankings instead of one**: "rising in papers" (arXiv volume) and "rising in discussion" (HN + HF articles),
  a second label and LSTM run on the discussion signal, `ranked_by: discussion` in `trends.json` and a toggle on the
  dashboard. Details in [TODO.md](TODO.md).
- **Continuous deployment**: a deploy job in `ci.yml` that pushes the images, deploys the api and the frontend on
merge and runs `just smoke-cloud`.
- **Operations**: an alerting policy on `severity>=ERROR` and the freshness WARNING, an uptime check.
- **Coverage**: ingestion and preprocessing above 50 % with recorded API fixtures.

## MS3 at a glance: requirement → where

| MS3 requirement | What we built | Code | Evidence |
|---|---|---|---|
| Experiment tracking | W&B in `topic_model` and `trends`: params, snapshot id, git sha, LSTM loss per epoch, precision@5 of every scorer, LSTM weights as a model artifact | `src/shared/rp_common/tracking.py` | [W&B loss](docs/evidence/screenshots/ms3_wandb_lstm_loss.png), [precision@5 export](docs/evidence/screenshots/ms3_wandb_precision_at_5.csv), [LSTM sweep](docs/evidence/screenshots/ms3_wandb_lstm_sweep.png) |
| Serverless training on Vertex AI | one training stage as a Vertex AI custom job on a pinned snapshot | `src/ml-workflow/submit_training.py`, `just train-vertex` | [custom job](docs/evidence/screenshots/vertex-custom-job.png) |
| Fine-tuning | the MiniLM retrieval encoder fine-tuned on our paper knowledge base (contrastive, title → abstract), recall@k before vs after on a time-ordered held-out set, as a Vertex AI custom job | `src/embedding-tuner/`, `just train-vertex --stage embedding` | [W&B run](docs/evidence/screenshots/ms3_wandb_embedding_tune.png), [Vertex job log + metrics](docs/evidence/screenshots/ms3_vertex_embedding_tune_log.png) |
| Multi-GPU / distributed | not applicable, see [§1](#why-no-multi-gpu-training) | – | – |
| Serverless deployment | the FastAPI api **and the web app** on Cloud Run, public, scale to zero | `scripts/deploy_api.sh`, `scripts/deploy_frontend.sh`, `just deploy-api`, `just deploy-frontend` | [deploy](docs/evidence/screenshots/ms3_cloud_run_deploy.png), [console](docs/evidence/screenshots/ms3_cloud_run_console.png), [public](docs/evidence/screenshots/ms3_cloud_run_public.png), [services + jobs](docs/evidence/screenshots/ms3_cloud_run_services.png), [app on its URL](docs/evidence/screenshots/ms3_frontend_url.png) |
| ML workflow on Vertex AI | KFP pipeline: resolve snapshot → preprocessing → topic model → trends | `src/ml-workflow/pipeline.py`, `just pipeline-vertex` | [pipeline DAG](docs/evidence/screenshots/pipeline-DAG.png) |
| Production monitoring | **structured JSON logs** on Cloud Run: one line per request (method, path, status, latency, trace), 4xx WARNING / 5xx ERROR with traceback; WARNINGs for stale data and LLM failures; data freshness in `/api/meta`; Cloud Run request / latency / error / memory metrics; [docs/monitoring.md](docs/monitoring.md) | `src/shared/rp_common/logging_utils.py`, `src/api-service/api/main.py` (`log_requests`, `freshness`) | [request log](docs/evidence/screenshots/ms3_cloud_logging_requests.png), [warnings](docs/evidence/screenshots/ms3_cloud_logging_warnings.png), [logs](docs/evidence/screenshots/ms3_cloud_logging.png), [metrics](docs/evidence/screenshots/ms3_cloud_run_metrics.png), [memory](docs/evidence/screenshots/ms3_cloud_run_metrics_resources.png) |
| Working API, documented and tested | 7 endpoints, Swagger, 42 api tests (unit + integration + system), smoke test against the deployed URLs (`just smoke-cloud`) | `src/api-service/` | [curl](docs/evidence/screenshots/ms3_cloud_run_curl.png), [explain with Gemini](docs/evidence/screenshots/ms3_cloud_run_explain_gemini.png), [smoke-cloud](docs/evidence/screenshots/ms3_smoke_cloud.png) |

## Changes from Milestone 2

**New in MS3**

| Area | Change | Where |
|---|---|---|
| Training | **W&B experiment tracking** in `topic_model` and `trends`; without `WANDB_API_KEY` the stages behave exactly as in MS2 (`experiments/*.jsonl` only) | `rp_common/tracking.py`, [docs/experiments.md](docs/experiments.md#experiment-2b-ms3-tracked-with-wb-two-ablations) |
| Training | **Vertex AI custom job** for one stage on a pinned snapshot, as `trainer-sa`, W&B key read from Secret Manager | `src/ml-workflow/submit_training.py` |
| Training | LSTM weights saved to `trends/<sid>/lstm.npz` and as a W&B artifact | `src/trend-scoring/` |
| Training | **Fine-tuning of the retrieval encoder** (`all-MiniLM-L6-v2`) on the NeurIPS / ICML / ICLR knowledge base: in-batch-negatives loss on (title or keyword query, abstract) pairs, time-ordered split, recall@1/5/10 and MRR before vs after; W&B run + model artifact; `models/embedding/<sid>/` in the bucket | `src/embedding-tuner/`, [§1](#fine-tune-the-retrieval-encoder) |
| Training | Two ablations tracked in W&B: logreg with a 7-day embargo, LSTM without the Hugging Face input | `just experiments <sid>` |
| Training | **LSTM hyperparameter sweep** (W&B, 12 trials) on a time-ordered train / validation / test split with a 7-day embargo; tuned vs default evaluated once on test, the defaults stay (precision@5 0.728 default vs 0.713 tuned) | `src/trend-scoring/trends/tune.py`, `just tune <sid>`, [Experiment 2c](docs/experiments.md#experiment-2c-ms3-lstm-hyperparameter-tuning-with-a-wb-sweep) |
| Pipeline | **Vertex AI Pipelines (KFP v2)**: preprocessing → topic_model → trends, same images as docker compose, runs in the project with GPU / CPU quota (`VERTEX_PROJECT`) | `src/ml-workflow/pipeline.py`, `scripts/setup_vertex_project.sh` |
| Pipeline | Nightly data collection moved from VM cron to **Cloud Scheduler → Workflows → Cloud Run Jobs** (ingestion → preprocessing) | `scripts/deploy_nightly.sh`, `just deploy-nightly` |
| Deployment | **API on Cloud Run** (public, read-only, scale to zero); same image as docker compose, only the environment differs | `scripts/deploy_api.sh` |
| Deployment | **Web app on Cloud Run** (`researchpulse-frontend`): the nginx config became a template rendered at start from `API_UPSTREAM` / `PORT`, so the same image runs under docker compose (`api:8000`, port 80) and on Cloud Run (the api's https URL with SNI, port 8080); runs as `frontend-sa`, a service account with no roles | `src/frontend-app/nginx.conf.template`, `scripts/deploy_frontend.sh`, `just deploy-frontend` |
| Deployment | The rag stage exports a file-based Chroma index `rag/<sid>/chroma/` to the bucket, so Cloud Run needs no Chroma server | `src/rag-indexer/rag/main.py` (`export_embedded`) |
| Deployment | MiniLM baked into the api image (no model download on a cold start) | `src/api-service/Dockerfile` |
| Deployment | No key files on GCP: Cloud Run, Vertex AI and the jobs use attached service accounts (ADC) | `rp_common/remote.py` |
| LLM | **Gemini for real**: `gemini-3.5-flash` on Vertex AI (location `global`) through the service account; on any LLM error the endpoint returns the template answer with `llm_error` instead of a 500 | `api/main.py` (`llm_backend`, `generate`, `explain`) |
| Monitoring | **Structured request logging**: a FastAPI middleware writes one line per request (method, path, status, latency, client, trace id); on Cloud Run every log line is JSON, so Cloud Logging gets `severity` and `httpRequest` as fields (`severity>=ERROR`, `httpRequest.status>=500`, `httpRequest.latency>"2s"`). 4xx WARNING, 5xx and unhandled exceptions ERROR with traceback. Locally the lines stay plain text | `rp_common/logging_utils.py` (`JsonFormatter`), `api/main.py` (`log_requests`), [docs/monitoring.md](docs/monitoring.md) |
| Monitoring | Data freshness in `/api/meta` (snapshot age, stale flag, data_until, warehouse vs served snapshot), logged as WARNING when stale | `api/main.py` (`freshness`) |
| API | Public watchlist is read-only (`WATCHLIST_WRITE` unset), the frontend disables the button | `api/main.py`, `src/frontend-app/` |
| API | Endpoint documentation with formats and examples; regression tests for the Gemini fallback, the Vertex path and the embedded index | `src/api-service/README.md`, `tests/test_api.py` |
| Tests | 42 api tests (MS2: none), 188 across all containers; the smoke test runs against the deployed URLs with `just smoke-cloud` (120 s per request for cold starts + Gemini); api tests ignore the developer's `.env` (`GEMINI_MODEL`, `GOOGLE_CLOUD_*`) | `src/api-service/tests/test_request_log.py`, `scripts/smoke_test.sh` |
| App | The topic page keeps the tab it was opened from (dashboard / researcher view / search) and its back link returns there | `src/frontend-app/app.js` (MS3; React app in `src/frontend-app/src/` since MS4) |

**Fixed since MS2**

- Hacker News starts on a fixed `start_date: 2023-09-01` like arXiv, which closes the 47-day gap that created fake growth labels.
- Ingestion pushes `state/` only after `raw/<sid>` reached the bucket, so a failed run never marks days done.
- `api` caches at most one snapshot (`lru_cache(maxsize=1)`) and deletes older embedded indexes, which prevents an out-of-memory error on a long-lived Cloud Run instance.
- The rag fingerprint includes the rag code version, so a code change rebuilds the index.
- Container images are pushed with the real git sha as a tag, and `.dockerignore` keeps `.env`, `secrets/` and `data/` out of the build context.

**Unchanged:** the data sources, the topic model, the LSTM and the backtest (§11), data versioning (§10), and the
local `just run` workflow (§9).

## 1. Reproduce training: W&B + Vertex AI custom job

### One-time setup

```bash
cp .env.example .env            # or: just setup
# .env: GCP_PROJECT, GCP_REGION, GAR_REPO, DATA_BUCKET; WANDB_PROJECT / WANDB_ENTITY (team)
# Vertex AI quota in another project? also VERTEX_PROJECT / VERTEX_REGION / VERTEX_A2=none
just setup-vertex-project       # creates trainer-sa and grants it the bucket, the images and the secrets
printf %s "$WANDB_API_KEY" | gcloud secrets create wandb-api-key --data-file=-   # W&B key for Vertex AI jobs
```

The W&B key never goes into the job spec, an image or git. The job receives only the secret's resource name
(`WANDB_API_KEY_SECRET`) and reads the key with its own identity (`trainer-sa` needs
`roles/secretmanager.secretAccessor`). Without the secret the job still runs and only writes `experiments/*.jsonl`.

### Train locally with W&B

```bash
# WANDB_API_KEY in .env, then e.g. the three tracked runs of Experiment 2b on one snapshot:
just experiments 20261023T064636Z-158194
```

Each run is one W&B run named `<stage>-<snapshot_id>`, and all stages of one snapshot share a W&B group. Each run logs
the `configs/pipeline.yaml` parameters, the snapshot id, the git sha, the image version, the LSTM loss per epoch, the
precision@5 of every scorer and `lstm.npz` as a model artifact.

### Train on Vertex AI (custom job)

```bash
just push-images                                             # images tagged :<git sha> in Artifact Registry
just train-vertex --snapshot-id 20261023T064636Z-158194 --wait                 # trends (LSTM + baselines)
just train-vertex --stage topic_model --snapshot-id <sid> --wait               # topic model
just train-vertex --snapshot-id <sid> --env TRENDS_EXPERIMENT=lstm-no-hf --env TRENDS_LSTM_USE_HF=0   # an ablation
```

| Job setting | Value | Why |
|---|---|---|
| image | `<region>-docker.pkg.dev/<project>/<repo>/<stage>:<git sha>` | the image tag pins the code; `configs/pipeline.yaml` is baked in |
| args | `-m <stage>.main --snapshot-id <sid>` | the snapshot id pins the input data (manifests) |
| machine | `e2-standard-4` (trends), `e2-highmem-4` (topic_model), CPU only | see below |
| identity | `trainer-sa` (bucket read/write, Vertex AI user, the W&B secret) | no key file |
| env | `DATA_BUCKET`, `GIT_COMMIT`, `WANDB_PROJECT`, `WANDB_TAGS=vertex-custom-job`, `WANDB_API_KEY_SECRET` | `--env KEY=VALUE` adds more; secrets are refused |

A run is reproducible from three things: the **image tag**, which pins the code and the config; the **snapshot id**,
which pins the data; and the **seed** (42), which is set in `configs/pipeline.yaml`. The stage pulls its inputs from
the bucket and pushes `trends/<sid>/` back, exactly as a local run does.

### Fine-tune the retrieval encoder

`/explain` retrieves papers with the generic `all-MiniLM-L6-v2` encoder before Gemini writes the explanation, so
retrieval quality bounds explanation quality. `src/embedding-tuner` fine-tunes that encoder on our own knowledge base
(26,850 NeurIPS / ICML / ICLR papers from the rag snapshot) without any labels: every paper gives one (query, abstract)
pair, where the query is the title or, for half of the pairs, a keyword list made from the title (the api queries the
index with a topic's keywords, not with a sentence). The loss is the in-batch-negatives contrastive loss
(MultipleNegativesRankingLoss / InfoNCE, batch 32, AdamW 2e-5, 1 epoch, 22M parameters). The split is time-ordered
like the rest of the project: train on papers up to 2024, evaluate on 2025+ papers, where every held-out query must
find its own abstract among 3,000 held-out abstracts (recall@1 / @5 / @10, MRR), measured with the base model first
and with the fine-tuned model after. Result on snapshot `20261023T064636Z-158194` (one epoch, 15.6 min on
e2-standard-8): keyword-query recall@1 **0.689 → 0.778**, recall@5 0.843 → 0.897; title-query recall@1 0.789 → 0.862.

```bash
just train-vertex --stage embedding --snapshot-id <rag sid> --wait       # Vertex AI custom job (e2-standard-8, ~25 min)
just tune-embedding <rag sid>                                            # same thing locally in docker
EMBTUNE_MAX_TRAIN_PAIRS=2000 EMBTUNE_MAX_EVAL_PAPERS=500 just tune-embedding <sid>   # 2-minute smoke run
```

Outputs: `models/embedding/<sid>/minilm-ft/` (the model), `metrics.json` and a manifest whose parent is the rag
snapshot, pushed to the bucket; the W&B run `embedding_tune-<sid>` has the loss per step, a before / after table and
the model as an artifact. Parameters: `configs/pipeline.yaml` → `embedding_tune`, overridable with `EMBTUNE_<NAME>`.
Results: [docs/experiments.md](docs/experiments.md#experiment-4-ms3-fine-tuning-the-retrieval-encoder). Since MS4 (2026-12-01) the
model is exported to ONNX (`models/embedding/<sid>/onnx/`, `just export-embedding-onnx <sid>`) and served by rag and
api through fastembed; the index is named after the model version and the api embeds queries with the model the rag
manifest names. On the real index, held-out papers queried by their author keywords in the `/explain` question are
found at rank 1 for 41.4 % instead of 31.9 % with the base model
([results of the served encoder](docs/experiments.md#ms5-serving-the-fine-tuned-encoder-2026-11-30)).

### Why no multi-GPU training

The LSTM has 32 hidden units and about 270k training windows. On 4 CPUs one epoch takes seconds and a full run takes
about 10 minutes, so data-parallel training across GPUs would mostly add communication overhead. The most expensive
step is the topic model's embedding of 280k posts. It is handled by caching embeddings by `post_id` and by fitting on a
50k sample (see [docs/experiments.md](docs/experiments.md)), not by more devices. The Vertex pipeline can still put
the topic model on an A100 (`--a2 topic-model`) when that quota exists.

## 2. Run the ML pipeline on Vertex AI Pipelines

```
resolve-snapshot → preprocessing → topic-model → trends
```

```bash
just push-images                                   # once per code change
just pipeline-vertex --compile-only                # writes researchpulse_pipeline.yaml, no GCP call
just pipeline-vertex --wait                        # submit and wait; image tag = current git sha
just pipeline-vertex --snapshot-id <sid> --wait    # pin a data version
```

Each step runs the same image and entrypoint as `docker compose`. The steps hand data to each other through the
bucket, and one snapshot id is passed to every step. KFP caching is off, because KFP cannot see the bucket.
`VERTEX_A2` sets the machine family: `all` uses 1×A100 for every step, `topic-model` uses the A100 for that step only,
and `none` uses E2/N1 CPUs. If the quota is in another project, the pipeline runs there while the data, the images
and the secrets stay in `GCP_PROJECT`. Details: [src/ml-workflow/README.md](src/ml-workflow/README.md).

**Data collection** is not part of the training pipeline. It runs every night as Cloud Run Jobs:

```bash
just deploy-nightly      # Cloud Scheduler → Workflows → Cloud Run Jobs: ingestion, preprocessing, daily hot list
just nightly-run         # run it once now
just nightly-status      # last executions of the workflow and its three jobs
just hot-fresh           # only the daily hot list, from a laptop: fetch the last 8 days, score, push
```

Exactly one nightly scheduler may write the bucket. The MS2 VM cron (`just schedule`) is legacy and must stay off.

## 3. Deploy the API and the app to Cloud Run

```bash
just push-images                 # all images to Artifact Registry, tagged :<git sha> and :0.3.0
just deploy-api                  # gcloud run deploy researchpulse-api ... (prints the URL)
just deploy-frontend             # researchpulse-frontend; reads the api URL from Cloud Run and sets API_UPSTREAM
just smoke-cloud                 # every endpoint + the app + the app→api proxy, against the public URLs
just deploy-api <tag>            # redeploy a specific image tag (e.g. roll back); same for deploy-frontend
```

Redeploying means running the same commands. Cloud Run keeps the previous revisions, so a rollback is either
`just deploy-api <old tag>` or moving traffic back to an older revision in the console.

Since MS4 `just push-images` first copies the rag query encoder (`rag.embedding_model`, the fine-tuned ONNX export)
from the bucket into the api image (`scripts/stage_models.py`), so it needs read access to the bucket. Switching the
encoder: `just export-embedding-onnx <sid>` (once), `just push-images`, `just deploy-api`, then run the rag stage; the
api follows `rag/LATEST` and its manifest, so index and query encoder switch together (roll back by pointing
`rag/LATEST` to the previous rag snapshot).

**Configuration** (all in [scripts/deploy_api.sh](scripts/deploy_api.sh), read from `.env`):

| Setting | Value | Why |
|---|---|---|
| service / region | `researchpulse-api` / `GCP_REGION` (`us-east1`) | same region as the bucket |
| image | `<region>-docker.pkg.dev/<project>/<repo>/api:<tag>` (or Docker Hub with `DOCKERHUB_ORG`) | |
| service account | `API_SA` (default: the team's data service account) | reads the bucket and calls Gemini through ADC; no key file in the service |
| access | `--allow-unauthenticated` (`API_PUBLIC=true`) | the teaching staff can call it; write endpoints stay off (`WATCHLIST_WRITE` unset) |
| resources | `--cpu 2 --memory 4Gi --concurrency 4 --timeout 300` | the api holds the warehouse, the Chroma index and MiniLM in memory; `/explain` waits on retrieval + Gemini |
| scaling | `--min-instances 0 --max-instances 2` | no cost while idle; a cold start downloads the snapshot (10–60 s, parallel since the MS4 warm-up) |
| env | `DATA_BUCKET`, `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION=global`, `GEMINI_MODEL=gemini-3.5-flash` | `CHROMA_HOST` unset → the api opens the file-based index `rag/<sid>/chroma/` |
| port | not set | uvicorn reads `$PORT` (8080 on Cloud Run) |

New data reaches the service without a redeploy: the api checks each stage's `LATEST` pointer in the bucket at most
once a minute.

**The app** ([scripts/deploy_frontend.sh](scripts/deploy_frontend.sh)): service `researchpulse-frontend`, image
`…/frontend:<tag>`, 1 vCPU / 256 Mi, 0–2 instances, `--allow-unauthenticated` (`FRONTEND_PUBLIC=false` to restrict),
runtime account `frontend-sa` (created by the script, **no roles**: nginx only serves files and proxies). The only
environment variable is `API_UPSTREAM`, the api's URL: nginx renders `/etc/nginx/templates/default.conf.template` from
it and from `PORT` (8080, set by Cloud Run) at start-up, and proxies `/api`, `/health`, `/docs`, `/openapi.json` to it
over https with SNI (`proxy_ssl_server_name on`), so the browser sees one origin and the api needs no CORS. Under
docker compose the same image gets the Dockerfile defaults (`http://api:8000`, port 80).

**Prerequisites (once).** The runtime service account needs `roles/storage.objectViewer`, `roles/aiplatform.user` and
`roles/serviceusage.serviceUsageConsumer`. The account that deploys needs `roles/run.admin`, `roles/iam.serviceAccountUser` on it (and `roles/iam.serviceAccountCreator` the first time the frontend is deployed). Full
table of the differences between docker compose and Cloud Run:
[src/api-service/README.md](src/api-service/README.md#cloud-run-ms3).

## 4. Use the API: endpoints and example calls

Interactive docs (Swagger): `https://researchpulse-api-128092105334.us-east1.run.app/docs`. All responses are JSON. Predictions are **batch**: the
pipeline writes `trends.json` (the LSTM's P(grow) per topic), and the api serves the latest snapshot, so a request
never runs the trend model. `/explain` does call the retriever and Gemini live.

| Method | Path | Parameters | Returns (main fields) |
|---|---|---|---|
| GET | `/health` | – | `{"status": "ok", "trends_snapshot": "<sid>", "watchlist_writable": false}` |
| GET | `/api/meta` | – | per stage `{snapshot_id, created_at, metrics, code_version}` + `freshness` |
| GET | `/api/trends` | `limit` 1–100 (default 10) | `{"asof", "ranked_by": "lstm", "topics": [{"rank", "topic_id", "label", "keywords", "confidence", "volume_7d", "growth_wow", "sparkline_28d", ...}]}` |
| GET | `/api/topics/{id}` | path `id` (int) | `{"topic", "trend", "daily": [{"day", "posts", "hn", "arxiv", "hf"}], "representative_posts", "recent_posts", "related_topics"}`; 404 for an unknown id |
| GET | `/api/topics/{id}/explain` | `k` papers (default 5) | `{"query", "explanation", "llm": "<model>" or null, "llm_error"?, "evidence": [{"similarity", "title", "venue", "year", "url", "text"}]}` |
| GET | `/api/search` | `q` (≥ 3 chars), `k` 1–20 | `{"query", "results": [same shape as evidence]}`; 422 on bad parameters |
| GET / POST / DELETE | `/api/watchlist[/{id}]` | path `id` | `{"topic_ids": [...]}`; POST / DELETE return **403** on the public deployment |
| POST | `/api/chat` (MS4) | body `{messages, context?}` | Server-Sent Events: `meta`, `tool`, `card`, `text` (answer in pieces), `done`; see [docs/assistant.md](docs/assistant.md) |
| GET | `/api/posts/search` (MS4) | `q` (3–200 chars), `mode`, `min_sim`, `k` | `{query, matches, summary, weekly: [{week, mentions, share, hn, arxiv, hf}], topics, posts}`; see [docs/post_search.md](docs/post_search.md) |
| GET | `/api/warmup` (MS4) | – | warm-up progress (ready, seconds per step, files downloaded); see [docs/cold_start.md](docs/cold_start.md) |
| GET | `/api/hot` | `limit` (1–50, default 10) | discussion hot list (not a forecast): `{available, asof, window_days, topics: [{label, heat, hn_stories, hf_articles, vs_usual, stories, articles, further_reading}]}` from the daily list `hot/<id>/hot.json` (then also `fresh: true, generated_at`) when it belongs to the served trends snapshot and is newer, else from `trends/<sid>/hot.json`; `available: false` for a snapshot without either |
| GET | `/api/hot/hf-trending` | `limit` (1–20, default 5) | Hugging Face's own trending community articles (cached 1 h): `{articles: [{title, url, author, upvotes}], fetched_at, stale}` |

Errors: `503 No '<stage>' data yet` before the first pipeline run; `404` for an unknown topic; `422` for invalid
parameters. An LLM failure never returns a 500: the response carries the template text and `llm_error`.

```bash
API=https://researchpulse-api-128092105334.us-east1.run.app
curl -s $API/health
curl -s "$API/api/trends?limit=3" | python3 -m json.tool | head -40
curl -s "$API/api/meta" | python3 -c "import json,sys; print(json.load(sys.stdin)['freshness'])"
TOP=$(curl -s "$API/api/trends?limit=1" | python3 -c "import json,sys; print(json.load(sys.stdin)['topics'][0]['topic_id'])")
curl -s $API/api/topics/$TOP | python3 -m json.tool | head -30
curl -s "$API/api/topics/$TOP/explain?k=3" | python3 -m json.tool
curl -s "$API/api/search?q=diffusion+language+models&k=3"
```

Example response of `/api/search` (shortened):

```json
{"query": "diffusion language models",
 "results": [{"similarity": 0.71, "title": "Diffusion-LM Improves Controllable Text Generation",
              "venue": "NeurIPS", "year": 2022, "url": "https://...", "text": "..."}]}
```

Every endpoint, parameter and configuration variable is documented in
[src/api-service/README.md](src/api-service/README.md).

## 5. Monitoring and logs

What is monitored, what the log lines look like and every query: [docs/monitoring.md](docs/monitoring.md). Summary:

| What | How | Where to look |
|---|---|---|
| Every API request: method, path, status, latency, client, trace id | `log_requests` middleware in `api/main.py`: one line per request. On Cloud Run the logger writes **JSON** (`rp_common/logging_utils.py`, automatic when `K_SERVICE` is set, `LOG_FORMAT=json\|text` to force), so Cloud Logging parses `severity` and `httpRequest` into fields; locally it is a plain text line in `docker compose logs api` | Logs Explorer (queries below), `just cloud-logs` |
| Errors | 4xx → WARNING (bad input, unknown topic); 5xx and unhandled exceptions → ERROR with the traceback (the exception is re-raised, FastAPI still answers 500) | Logs Explorer `severity>=ERROR` |
| Data freshness | `/api/meta` → `freshness`: age of the served snapshot, `stale` if older than `STALE_AFTER_HOURS`, `data_until`, rows per stage, and whether the warehouse is newer than the served snapshot (a nightly run happened, training did not) | `curl $API/api/meta`; a WARNING log line per condition |
| LLM failures | every Gemini error (quota, credentials, outage) is logged as a WARNING with the exception type, and the response carries `llm_error` | Logs Explorer |
| Bucket unreachable | WARNING `could not refresh <stage>/LATEST from the bucket` (the api keeps serving the cached snapshot) | Logs Explorer |
| Requests, latency percentiles, 5xx, instances, CPU, memory, billable time | Cloud Run built-in metrics; the api sits at ~65 % of its 4 Gi, the ~30 s latency points are cold starts | Cloud Console → Cloud Run → `researchpulse-api` → **Metrics** |
| Nightly data run | Workflows + Cloud Run Jobs executions | `just nightly-status`; Cloud Run → Jobs → `<job>` → Logs |
| Training runs | W&B (loss, precision@5), Vertex AI job / pipeline state and logs | W&B project `researchpulse`; Vertex AI → Training / Pipelines |

A request line as Cloud Logging stores it (`jsonPayload` + `httpRequest`, the trace key links it to Cloud Run's own
request log of the same request):

```json
{"severity": "INFO", "message": "GET /api/trends -> 200 in 41 ms", "stage": "api", "path": "/api/trends", "latency_ms": 41.2,
 "httpRequest": {"requestMethod": "GET", "requestUrl": "https://…/api/trends?limit=5", "status": 200, "latency": "0.041s", "remoteIp": "…", "userAgent": "curl/8.7.1"},
 "logging.googleapis.com/trace": "projects/unique-voice-511517-b8/traces/…"}
```

**Logs Explorer queries** (Cloud Console → Logging → Logs Explorer, project `unique-voice-511517-b8`):

```
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" jsonPayload.stage="api"
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" severity>=WARNING
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" httpRequest.status>=500
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" httpRequest.latency>"2s"
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" jsonPayload.path="/api/search"
resource.type="cloud_run_revision" resource.labels.service_name="researchpulse-api" severity=WARNING (jsonPayload.message:"stale" OR jsonPayload.message:"warehouse" OR jsonPayload.message:"Gemini")
```

From a terminal:

```bash
just cloud-logs                                                             # last 20 api lines (time, severity, message)
gcloud run services logs read researchpulse-api --region us-east1 --limit 50
```

**Logs Explorer** — a request line expanded (`jsonPayload` with `path`, `latency_ms`, `stage`; the summary row is
rendered from `httpRequest`), and the WARNING view: a 404 and a 422 from the middleware, an LLM fallback, and the
freshness rule `warehouse … is newer than the served trends snapshot` that fired after a real nightly run on 2026-11-11:

![Cloud Logging: a structured request line](docs/evidence/screenshots/ms3_cloud_logging_requests.png)

![Cloud Logging: warnings](docs/evidence/screenshots/ms3_cloud_logging_warnings.png)

**Metrics** (Cloud Run → researchpulse-api → Metrics): request count split by status class (2xx / 4xx), latency
percentiles (the ~30 s points are cold starts: scale to zero, the first request downloads the snapshot), instance
count going back to 0, and container memory at ~65 % of 4 Gi (the warehouse + Chroma index in memory):

![Cloud Run metrics](docs/evidence/screenshots/ms3_cloud_run_metrics.png)

![Cloud Run metrics: instances, CPU, memory](docs/evidence/screenshots/ms3_cloud_run_metrics_resources.png)

Planned for MS5: an alerting policy on `severity>=ERROR` / the freshness WARNING, an uptime check.

## 6. Tests

| Type | What | Run |
|---|---|---|
| unit | one function on in-memory inputs, in every container (`src/*/tests/`) | `just test` (inside the images) or `just test-local` (uv venvs) |
| integration | several parts together: files on disk, a bucket stand-in, the embedded Chroma index | `just test -m integration` |
| system | the REST API over a full tiny snapshot (dashboard → detail → explain → watchlist) | `just test -m system` |
| pipeline | the KFP pipeline compiles | `cd src/ml-workflow && uv run pytest -q` |
| smoke (local) | every endpoint of the running stack + the app + the app→api proxy answer with the right shape | `just smoke` |
| smoke (deployed) | the same checks against the two Cloud Run URLs (read from gcloud), 120 s per request | `just smoke-cloud` |

`just test` runs the unit, integration and system tests of every container; the test and coverage counts per
container are on each CI run's summary page ([MS4 tests](#ms4-tests-and-coverage)). The api suite never reaches the bucket or Gemini and
ignores the developer's `.env` (`GEMINI_MODEL`, `GOOGLE_CLOUD_*`), so it asserts the code's defaults.

The api tests cover the Gemini fallback (a failed call returns the template
answer, not a 500), the Vertex AI path (ADC, global and regional endpoints), the embedded Chroma index used on Cloud
Run, the read-only watchlist, the freshness checks, and the request-log middleware and JSON formatter
(`tests/test_request_log.py`: severity per status class, `httpRequest` fields, trace id, traceback in the JSON line).

## 7. Evidence: screenshots

All screenshots are in [docs/evidence/screenshots/](docs/evidence/screenshots/).

| Shows | File |
|---|---|
| W&B: LSTM training loss per epoch (baseline vs ablations) | [ms3_wandb_lstm_loss.png](docs/evidence/screenshots/ms3_wandb_lstm_loss.png) |
| W&B: precision@5 of every scorer, exported | [ms3_wandb_precision_at_5.csv](docs/evidence/screenshots/ms3_wandb_precision_at_5.csv) |
| W&B: LSTM hyperparameter sweep (validation precision@5 per trial, parameter importance) | [ms3_wandb_lstm_sweep.png](docs/evidence/screenshots/ms3_wandb_lstm_sweep.png) |
| Vertex AI custom job | [vertex-custom-job.png](docs/evidence/screenshots/vertex-custom-job.png) |
| W&B: fine-tuning of the retrieval encoder (loss, recall@k before / after) | [ms3_wandb_embedding_tune.png](docs/evidence/screenshots/ms3_wandb_embedding_tune.png) |
| Vertex AI custom job log of the fine-tune + `metrics.json` from the bucket | [ms3_vertex_embedding_tune_log.png](docs/evidence/screenshots/ms3_vertex_embedding_tune_log.png) |
| Vertex AI Pipelines run graph | [pipeline-DAG.png](docs/evidence/screenshots/pipeline-DAG.png) |
| Cloud Run deploy output | [ms3_cloud_run_deploy.png](docs/evidence/screenshots/ms3_cloud_run_deploy.png) |
| Cloud Run service in the console | [ms3_cloud_run_console.png](docs/evidence/screenshots/ms3_cloud_run_console.png) |
| Public access (`allUsers` → `run.invoker`) | [ms3_cloud_run_public.png](docs/evidence/screenshots/ms3_cloud_run_public.png) |
| **`curl` against the deployed service** | [ms3_cloud_run_curl.png](docs/evidence/screenshots/ms3_cloud_run_curl.png) |
| `/explain` answered by Gemini on Vertex AI | [ms3_cloud_run_explain_gemini.png](docs/evidence/screenshots/ms3_cloud_run_explain_gemini.png) |
| `/api/search` on Cloud Run | [1](docs/evidence/screenshots/ms3_cloud_run_search1.png) · [2](docs/evidence/screenshots/ms3_cloud_run_search2.png) · [3](docs/evidence/screenshots/ms3_cloud_run_search3.png) |
| rag stage exporting the embedded index | [ms3_rag_export_log.png](docs/evidence/screenshots/ms3_rag_export_log.png) |
| **The app on its Cloud Run URL** (researcher view → topic, Gemini explanation) | [ms3_frontend_url.png](docs/evidence/screenshots/ms3_frontend_url.png) |
| Cloud Run console: api + frontend services and the two nightly jobs, instances scaling to zero | [ms3_cloud_run_services.png](docs/evidence/screenshots/ms3_cloud_run_services.png) |
| **`just smoke-cloud` against both public URLs** | [ms3_smoke_cloud.png](docs/evidence/screenshots/ms3_smoke_cloud.png) |
| Cloud Logging: a structured request line (`jsonPayload`, `httpRequest`) | [ms3_cloud_logging_requests.png](docs/evidence/screenshots/ms3_cloud_logging_requests.png) |
| Cloud Logging: WARNINGs (404 / 422, LLM fallback, freshness rule after a nightly run) | [ms3_cloud_logging_warnings.png](docs/evidence/screenshots/ms3_cloud_logging_warnings.png) |
| `just cloud-logs` from a terminal | [ms3_cloud_logs_cli.png](docs/evidence/screenshots/ms3_cloud_logs_cli.png) |
| Cloud Logging: request log lines + freshness WARNINGs (Cloud Run Logs tab) | [ms3_cloud_logging.png](docs/evidence/screenshots/ms3_cloud_logging.png) |
| Cloud Run metrics: request count by status, latency percentiles | [ms3_cloud_run_metrics.png](docs/evidence/screenshots/ms3_cloud_run_metrics.png) · [requests](docs/evidence/screenshots/ms3_cloud_run_metrics_requests.png) |
| Cloud Run metrics: instances, billable time, CPU, memory | [ms3_cloud_run_metrics_resources.png](docs/evidence/screenshots/ms3_cloud_run_metrics_resources.png) |
| MS2: app, Swagger, VM, bucket, Artifact Registry | `01_…` – `08_…` in the same folder |

Other evidence: the raw backtests of the count-lag comparison (lag 30 / 14 / 7 × 3 LSTM seeds: `backtest.json`, logs,
`summary.csv`) are in [docs/evidence/lag_ablation_20261116T033031Z-81340a/](docs/evidence/lag_ablation_20261116T033031Z-81340a/) ([Experiment 5](docs/experiments.md#experiment-5-ms5-count-lag-7--14--30-days)).

![W&B sweep: validation precision@5 per trial, parameter importance](docs/evidence/screenshots/ms3_wandb_lstm_sweep.png)

![W&B: LSTM training loss per epoch](docs/evidence/screenshots/ms3_wandb_lstm_loss.png)

![curl against the Cloud Run service](docs/evidence/screenshots/ms3_cloud_run_curl.png)

![The app on Cloud Run](docs/evidence/screenshots/ms3_frontend_url.png)

---

*Sections 8–13 describe the system itself; they are carried over from MS2 and updated where MS3 and MS4 changed something.*

## 8. Repository layout

The `src/` folders follow the course template
([dlops-io/project-setup-template](https://github.com/dlops-io/project-setup-template/tree/milestone3)). Our project
has four additional containers: `trend-scoring`, `rag-indexer`, `embedding-tuner` and `shared`.

```
.
├── docker-compose.yml        # the whole pipeline + app, one command (all containers share one GCS bucket)
├── docker-compose.gar.yml    # same stack, images pulled from Artifact Registry (just run-gar)
├── justfile                  # just run | pipeline | test | smoke | push-images | train-vertex | pipeline-vertex | deploy-api | deploy-frontend | smoke-cloud | cloud-logs | ...
├── .env.example              # settings & switches (copy to .env, never commit .env)
├── configs/pipeline.yaml     # every stage's parameters (recorded in each manifest, baked into the images)
├── src/                      # one folder per container (course template layout)
│   ├── data-collector/       # ingestion: Hacker News · arXiv · Hugging Face Daily Papers → raw jsonl
│   ├── data-processor/       # preprocessing: normalize · clean · language filter · dedup · hash authors → parquet
│   ├── model-training/       # topic_model: MiniLM embeddings → BERTopic (UMAP + HDBSCAN + c-TF-IDF) | KMeans
│   ├── trend-scoring/        # trends: topic×day series → LSTM (primary) vs baselines; backtest; W&B
│   ├── rag-indexer/          # rag: paper knowledge base → chunk → embed → ChromaDB (+ file-based export)
│   ├── embedding-tuner/      # MS3: fine-tunes the MiniLM retrieval encoder on the knowledge base (W&B, Vertex AI)
│   ├── api-service/          # api: FastAPI backend, deployed on Cloud Run (MS3)
│   ├── frontend-app/         # frontend: React 18 + Vite app (5 screens + assistant) served by nginx, proxies /api; on Cloud Run (MS3)
│   ├── ml-workflow/          # MS3: Vertex AI Pipelines (pipeline.py) + Vertex AI custom job (submit_training.py)
│   ├── shared/               # rp_common: snapshot ids, manifests, GCS store, logging (JSON on Cloud Run), embeddings, W&B tracking
│   ├── model-deploy/         # Cloud Run deploy lives in scripts/deploy_api.sh + deploy_frontend.sh (see its README)
│   ├── mcp-service/          # placeholder (later milestone)
│   └── deployment/           # MS5: Pulumi (GKE, IAM) + Kubernetes manifests (k8s/)
├── scripts/                  # deploy_api.sh · deploy_frontend.sh · deploy_nightly.sh · setup_vertex_project.sh · push_images.sh · smoke_test.sh · ...
├── notebooks/                # eda.ipynb: interactive EDA on the real pipeline data
├── data/kb/raw/              # RAG knowledge base: conference paper files (committed to git)
└── docs/                     # architecture · monitoring · experiments · pipeline · rag · data_versioning · setup_vm · evidence/
```

Each container has its own `Dockerfile`, `pyproject.toml`, `uv.lock`, package folder, `tests/` and `README.md`.

| I want to… | Go to |
|---|---|
| understand the app design (Process / Execution / State, GCP services, MS3 production architecture) | [docs/architecture.md](docs/architecture.md) |
| see what is monitored and how to read the logs | [docs/monitoring.md](docs/monitoring.md) |
| see the experiments, results and limits | [docs/experiments.md](docs/experiments.md) |
| read about one container | its `README.md`: [ingestion](src/data-collector/README.md) · [preprocessing](src/data-processor/README.md) · [topic_model](src/model-training/README.md) · [trends](src/trend-scoring/README.md) · [rag](src/rag-indexer/README.md) · [api](src/api-service/README.md) · [frontend](src/frontend-app/README.md) · [ml-workflow](src/ml-workflow/README.md) |
| change a parameter | [configs/](configs/README.md) |
| set up a VM / GCP | [docs/setup_vm.md](docs/setup_vm.md), [scripts/](scripts/README.md) |
| see open items | [TODO.md](TODO.md) |

## 9. Local quick start (docker compose)

```bash
git clone <repo> researchpulse && cd researchpulse && git checkout milestone4
just setup        # creates .env and secrets/; set DATA_BUCKET (docs/setup_vm.md)
just run          # build + run the pipeline + start the app: http://localhost:8080, API docs http://localhost:8000/docs
just logs         # follow all container logs
just test         # unit tests inside the containers
just smoke        # smoke test against the running stack
just stop
```

| Container | Input | Output (`data/<stage>/<snapshot_id>/`) | Key libraries |
|---|---|---|---|
| `ingestion` | HN Algolia / arXiv / Hugging Face APIs | `raw/…/{hackernews,arxiv,huggingface,hf_articles}.jsonl` | urllib, fastembed |
| `preprocessing` | raw snapshot | `processed/…/posts.parquet` + cumulative `warehouse/posts.parquet` | pandas, pyarrow, langdetect |
| `topic_model` | warehouse | `topics/…/{doc_topics.parquet, topics.json}` | fastembed (ONNX MiniLM), BERTopic |
| `trends` | warehouse + topics | `trends/…/{topic_daily.parquet, trends.json, backtest.json, lstm.npz}` | JAX + optax, scikit-learn |
| `rag` | paper files in `data/kb/raw/` | ChromaDB collection + `rag/…/{papers, chunks}.parquet`, `chroma/` | chromadb, fastembed |
| `api` | latest snapshots | REST API (:8000 locally, Cloud Run in MS3) | FastAPI, uvicorn |
| `frontend` | `/api/*` | web app (:8080 locally, Cloud Run in MS3) | React 18 + Vite, nginx |

Data sources and how each one is collected (7-day lag with an HN engagement refresh at 30 days, the HN AI/ML filter, Hugging Face as an attention signal):
[src/data-collector/README.md](src/data-collector/README.md).

## 10. Data versioning

Every pipeline run gets one snapshot id, for example `20261023T064636Z-158194`. Each stage writes
`<stage>/<snapshot_id>/manifest.json` (in the bucket and in the local cache). The manifest records the parameters,
the SHA-256 and row count of every output, the parent snapshot it consumed, and the image version and git commit.
`<stage>/LATEST` points to the newest snapshot. `SNAPSHOT_ID=<id>` (or `--snapshot-id` on Vertex AI) re-runs a stage
on an exact data version. The API exposes all of this at `GET /api/meta`. See
[docs/data_versioning.md](docs/data_versioning.md).

```
gs://unique-voice-511517-b8-researchpulse-data/data/
├── state/ · raw/<sid>/ · raw/LATEST                ← ingestion (nightly Cloud Run job)
├── processed/<sid>/ · warehouse/posts.parquet      ← preprocessing (nightly Cloud Run job / Vertex pipeline)
├── topics/<sid>/                                   ← topic_model (Vertex pipeline / custom job)
├── trends/<sid>/ (incl. lstm.npz)                  ← trends (Vertex pipeline / custom job)
├── fresh/<id>/ · hot/<id>/ · hot/LATEST            ← daily hot list (nightly: ingestion writes fresh/, the trends image scores it)
├── explanations/<trends sid>/                      ← precomputed explanations (just precompute-explanations)
├── rag/<sid>/ (incl. chroma/) · kb/raw/            ← rag
└── experiments/*.jsonl                             ← experiment logs (W&B is the richer view)
```

## 11. Models and experiments

- **Retrieval encoder (MS4):** the MiniLM fine-tuned on the paper knowledge base (MS3) serves rag and the api since
  2026-12-01: recall@1 of held-out papers for `/explain`-style queries 0.319 → 0.414 ([Experiment 4](docs/experiments.md#ms5-serving-the-fine-tuned-encoder-2026-11-30)).
- **Topics:** all-MiniLM-L6-v2 embeddings (384-d) → BERTopic (UMAP to 5 dims, HDBSCAN, c-TF-IDF keywords), fitted on
  a 50k sample and applied to every post with `transform()`. KMeans is the baseline.
- **Trends, primary model: LSTM.** One LSTM is shared by all topics. It reads the last 28 days of a topic (volume,
  engagement, authors, share of the day's posts, per-source counts) and outputs P(next-7-day volume ≥ 1.3× the last 7
  days). It is compared with the three MS1 baselines, engagement, a rule score and a logistic regression.
- **Evaluation:** time-ordered backtest with a 7-day embargo; metric precision@5. Latest result (snapshot
  `20261023T064636Z-158194`, tracked in W&B): **LSTM 0.674**, logreg 0.572, engagement 0.222, popularity 0.138, with
  a base rate of 0.195.
- **Count lag 7 vs 30 days (MS4):** collecting 7 days after posting, with HN engagement refreshed at 30 days and read
  only once final, shows no measurable loss in a backtest on one fixed snapshot (LSTM precision@5 0.709 ± 0.014 vs
  0.705 ± 0.014 over 3 seeds; logreg 0.605 vs 0.583, also with its embargo), while the ranking is 23 days fresher.
  The post set at T-7 is not simulated; limits in [Experiment 5](docs/experiments.md#experiment-5-ms5-count-lag-7--14--30-days).
- **Hyperparameter tuning (MS3):** a W&B sweep (12 trials, scored on a separate validation period) did not beat
  the defaults on the held-out test period (precision@5 0.728 default vs 0.713 tuned), so `configs/pipeline.yaml`
  keeps the defaults; 40 / 60 epochs overfit. See [Experiment 2c](docs/experiments.md#experiment-2c-ms3-lstm-hyperparameter-tuning-with-a-wb-sweep).
- **Next steps:** report precision@5 separately for HN-dominated and arXiv-dominated topics (and compute the `share`
  feature per source); fit the topic model on a sample stratified by source (HN is ~17 % today) and strip URLs from
  HN text before the c-TF-IDF keywords; walk-forward backtest of the LSTM.

Datasets, hyperparameters, all results, ablations and known limits: [docs/experiments.md](docs/experiments.md).

## 12. RAG pipeline (LLM track)

The knowledge base is a corpus of NeurIPS / ICML / ICLR papers in `data/kb/raw/`, separate from the daily trend
data. Papers are normalized, deduplicated, chunked (200-word windows, overlap 40), embedded with MiniLM and stored in
ChromaDB with their metadata. Since MS4 (2026-12-01) the encoder is the MiniLM fine-tuned on this knowledge base (ONNX export,
`rag.embedding_model`); `just demo` and rag snapshots built before 2026-12-01 use the base `all-MiniLM-L6-v2`. In MS3 the rag stage also exports the collection as a file-based index
`rag/<sid>/chroma/` to the bucket, and the api on Cloud Run opens it without a Chroma server.
`GET /api/search` returns the top-k chunks. `GET /api/topics/{id}/explain` retrieves papers for a topic's keywords
and asks Gemini (Vertex AI) for an explanation grounded in those papers with `[n]` citations. Design:
[docs/rag.md](docs/rag.md).

## 13. Responsible data use

- We collect only public data: HN stories (no comment texts), arXiv metadata and public Hugging Face metadata.
- Author names are replaced by salted SHA-256 hashes during preprocessing. The salt comes from Secret Manager on GCP.
- No keys in git or in images: `.env` and `secrets/` are git-ignored and excluded from the build context. On GCP every
  service runs as an attached service account (ADC).
- Least privilege: the api's identity only reads the bucket and calls Vertex AI; `trainer-sa` reads and writes the
  bucket and reads only the secrets it needs. The public API is read-only.
