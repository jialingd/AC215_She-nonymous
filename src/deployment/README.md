# Deployment: Kubernetes (GKE) + CI/CD (MS5)

The app runs on a **GKE Autopilot** cluster. The infrastructure is code (**Pulumi**, this folder); the app's
Kubernetes objects are the manifests in [`k8s/`](k8s/), rolled out by [`scripts/deploy_k8s.sh`](../../scripts/deploy_k8s.sh),
by hand or automatically by GitHub Actions on every merge to `main`.

```
                 GitHub Actions (.github/workflows/ci.yml)
 PR / push ──► lint ─► build once ─► push ghcr.io/…/researchpulse-<svc>:<sha>
                         ├─► test (every container, 70 % gate on api + rp_common)
                         ├─► e2e (Playwright on the pushed images)
                         └─► api-integration (the api image, every endpoint over HTTP)
 merge to main ──► promote (crane copy, same digest) ─► Artifact Registry
                 └► deploy: kubectl apply (image@digest) ─► rollout ─► smoke test ─► rollback on failure

 GKE Autopilot "researchpulse" (namespace researchpulse)
   Service frontend (LoadBalancer, static IP) ─► Deployment frontend (nginx + React)
                                                   └─ /api, /docs, /health ─► Service api (ClusterIP) ─► Deployment api
   api pods ── Workload Identity (KSA api → researchpulse-api-gke) ──► GCS bucket (snapshots), Vertex AI (Gemini)
```

| File | What |
|---|---|
| `__main__.py`, `Pulumi.yaml`, `requirements.txt` | Pulumi program: cluster, static IP, api service account + Workload Identity, GitHub Workload Identity Federation + deployer account |
| `k8s/namespace.yaml` | namespace `researchpulse` |
| `k8s/api.yaml` | ServiceAccount (Workload Identity), Deployment, ClusterIP Service of the api |
| `k8s/frontend.yaml` | Deployment and LoadBalancer Service of the frontend |
| `../../scripts/deploy_k8s.sh` | render (`envsubst`) + `kubectl apply` + rollout + smoke test + rollback |
| `../../scripts/promote_images.sh` | copy the CI-built images from GHCR to Artifact Registry without rebuilding |

## Prerequisites

- `gcloud` logged in with rights to create the resources (project Owner, or Editor + Security Admin), plus the
  GKE auth plugin: `gcloud components install gke-gcloud-auth-plugin`
- [Pulumi CLI](https://www.pulumi.com/docs/install/), Python 3.10+, `kubectl`, `envsubst` (gettext), optionally `crane`
- `.env` with `GCP_PROJECT`, `GCP_REGION`, `GAR_REPO`, `DATA_BUCKET` (as for the Cloud Run deploy)

## 1. Create the infrastructure (once)

```bash
cd src/deployment
gcloud storage buckets create gs://$GCP_PROJECT-pulumi-state --location=$GCP_REGION   # Pulumi state, once
pulumi login gs://$GCP_PROJECT-pulumi-state
pulumi stack init dev                       # asks for a passphrase that encrypts secrets in the state
pulumi config set gcp:project $GCP_PROJECT
pulumi config set gcp:region $GCP_REGION
pulumi config set dataBucket $DATA_BUCKET   # gs://<bucket>/data
pulumi up                                   # ~10 min (the cluster)
pulumi stack output                         # cluster, app_url, GCP_WIF_PROVIDER, GCP_DEPLOY_SA, ...
```

## 2. Connect GitHub Actions (once)

GitHub → Settings → Secrets and variables → Actions → **Variables** (no secrets needed, there is no key):

| Variable | Value |
|---|---|
| `GCP_WIF_PROVIDER` | `pulumi stack output GCP_WIF_PROVIDER` |
| `GCP_DEPLOY_SA` | `pulumi stack output GCP_DEPLOY_SA` |
| `GCP_PROJECT`, `GCP_REGION`, `GAR_REPO`, `DATA_BUCKET` | the values from `.env` |

Only workflows of this repository can use the deployer account (`attribute_condition` in `__main__.py`).

## 3. Deploy

Automatic: every merge to `main` runs build → tests → promote → deploy. By hand (e.g. the first time, or a rollback
to an older commit):

```bash
bash scripts/promote_images.sh <sha>    # only if CI has not promoted that commit yet
bash scripts/deploy_k8s.sh <sha>        # prints the app URL: http://<static IP>
kubectl -n researchpulse get deployments,pods,services
kubectl -n researchpulse logs deploy/api -f
```

Roll back: `bash scripts/deploy_k8s.sh <older sha>`, or `kubectl -n researchpulse rollout undo deployment/api`.

## 4. Scaling demo (manual)

The Deployments set no replica count, so a redeploy keeps whatever was scaled by hand. Autopilot adds or removes
capacity on its own as pods come and go.

```bash
kubectl -n researchpulse get deploy                                    # 1/1 each
kubectl -n researchpulse scale deployment/frontend --replicas=3        # scale up
kubectl -n researchpulse scale deployment/api --replicas=2
kubectl -n researchpulse get pods -w                                   # new pods: Pending -> Running -> Ready
# optional load while scaled up (https://github.com/rakyll/hey):
hey -z 60s -c 20 http://<static IP>/api/trends?limit=10
kubectl -n researchpulse top pods                                      # CPU / memory per pod
kubectl -n researchpulse scale deployment/frontend --replicas=1        # scale down
kubectl -n researchpulse scale deployment/api --replicas=1
kubectl -n researchpulse get events --sort-by=.lastTimestamp | tail -20   # ScalingReplicaSet events = evidence
```

Save the terminal output and a screenshot of Cloud Console → Kubernetes Engine → Workloads under
`docs/evidence/screenshots/ms5_k8s_scale_*.png`.

## Cost and teardown

Autopilot bills the pods' requests: the api (2 vCPU, 4 GiB) and one frontend pod cost roughly $2.5–3 per day,
plus the load balancer (~$0.6 per day). After the course:

```bash
kubectl delete namespace researchpulse     # releases the load balancer
cd src/deployment && pulumi destroy        # cluster, IP, service accounts, identity pool
```

## Known limitations

- The app is served over HTTPS at https://136-82-142-208.sslip.io via a GKE Ingress with a Google-managed
  certificate (global static IP `researchpulse-https`); the plain-HTTP LoadBalancer at http://34.75.247.35 stays for
  CI's smoke test. The Cloud Run deployment (MS3, https) stays available as before.
- One api replica downloads the latest snapshot at start-up (10–60 s), so a new pod becomes ready only after that;
  the rolling update keeps the old pod serving meanwhile.
- The deploy job deploys api + frontend. The nightly data jobs and Vertex AI training still run as in MS3
  (Cloud Run Jobs, `just pipeline-vertex`).
