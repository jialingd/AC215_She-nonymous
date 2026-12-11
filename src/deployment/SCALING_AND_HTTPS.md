# Autoscaling and HTTPS (MS5)

Complements [README.md](README.md) (cluster, CI/CD). Two additions:

| What | Where | How it works |
|---|---|---|
| Autoscaling | `k8s/hpa.yaml` | a HorizontalPodAutoscaler per Deployment, target 40 % of the pod's CPU request (one uvicorn process tops out at ~50 % of the api's 2 vCPU): frontend 1–4 pods, api 1–3 pods (each api pod is 2 vCPU / 4 GiB). GKE Autopilot adds and removes the machines for the pods. Scale-down waits 2 min (frontend) / 5 min (api, a new pod first downloads the snapshot). |
| HTTPS | `k8s/frontend-https.yaml`, `https_ip.py` | GKE Ingress = global external Application Load Balancer on the global static IP `researchpulse-https`, Google-managed certificate for `<ip-with-dashes>.sslip.io` (sslip.io resolves that name to the IP inside it, so no DNS zone is needed), `http://` redirected to `https://`, backend timeout 300 s for cold starts, Gemini and the streamed assistant. |
| Scaling demo | `.github/workflows/scaling-demo.yml` | Actions → Scaling demo → Run workflow: `hey` load test on the app, HPA replicas and CPU every 15 s, autoscaler events; all in the run summary and the `scaling-demo` artifact. |

`scripts/deploy_k8s.sh` (CI deploy job on every merge to main) applies `hpa.yaml` always, and `frontend-https.yaml`
only when the global address exists, so nothing breaks before it is created. The plain-HTTP LoadBalancer
(`http://<regional IP>`) stays; CI's smoke test keeps using it, the HTTPS status is printed after it.

## One-time setup for HTTPS (project owner)

The CI deployer account may read but not create IP addresses, so the global address is created once by someone with
rights on the project, either with Pulumi (preferred, it is in the code) or with gcloud:

```bash
cd src/deployment && pulumi up            # creates (or adopts) the global address researchpulse-https
# or, without Pulumi:
gcloud compute addresses create researchpulse-https --global --project <GCP_PROJECT>
gcloud compute addresses describe researchpulse-https --global --project <GCP_PROJECT> --format='value(address)'
```

`https_ip.py` adopts an address created with gcloud (`import_`), so both orders work. Then redeploy (merge to main,
or re-run the last CI run on main, or `bash scripts/deploy_k8s.sh <sha>`). The app is at
`https://<a-b-c-d>.sslip.io` once the certificate is Active, 15–60 min after the first deploy:

```bash
kubectl -n researchpulse get ingress frontend                                  # ADDRESS = the global IP
kubectl -n researchpulse describe managedcertificate frontend-cert             # Status: Provisioning -> Active
curl -I http://<a-b-c-d>.sslip.io/                                             # 301 to https://
curl -s https://<a-b-c-d>.sslip.io/health
```

Cost: the global load balancer adds about $0.6 per day; extra api pods cost about $2.5 per pod per day while they run.

## Scaling demo

1. Merge to main (the deploy applies the HPAs), check `kubectl -n researchpulse get hpa`.
2. Actions → Scaling demo → Run workflow (defaults: 50 clients for 300 s on `/api/trends?limit=50`, then 480 s
   cool-down). If the api does not pass 40 % CPU, raise `concurrency` or load a heavier path such as
   `/api/posts/search?q=agents`.
3. Evidence: the run summary (max replicas per Deployment, HPA / pod table every 15 s, events
   `SuccessfulRescale`), plus a screenshot of Cloud Console → Kubernetes Engine → Workloads during the load, saved as
   `docs/evidence/screenshots/ms5_k8s_scale_*.png`.

By hand, with kubectl access:

```bash
kubectl -n researchpulse get hpa -w                       # terminal 1
hey -z 300s -c 50 "http://<regional IP>/api/trends?limit=50"   # terminal 2
kubectl -n researchpulse get events --sort-by=.lastTimestamp | grep -E 'SuccessfulRescale|ScalingReplicaSet'
```

With the HPAs in place, `kubectl scale` (README §4) is overridden by the autoscaler within a minute; change
`minReplicas` / `maxReplicas` in `hpa.yaml` instead.
