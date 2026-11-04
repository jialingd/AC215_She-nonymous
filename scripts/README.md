# scripts/

Helper scripts. Most of them are wrapped by a `just` target (`just` lists everything).

| Script | just recipe | What it does |
|---|---|---|
| `run_local.sh` | `just local` | runs pipeline stages without Docker, each in its own uv venv, on real API data (`scripts/run_local.sh preprocessing topic_model` for selected stages) |
| `service_dir.sh` | (used by `just lock`, `just test-local`, `run_local.sh`) | maps a stage name (`ingestion`, `topic_model`, …) to its folder under `src/` |
| `collect_evidence.sh` | `just evidence` | copies logs, manifests and key outputs of the latest run into `docs/evidence/<sid>/` |
| `install_cron.sh` | `just schedule` | **legacy (MS2), replaced by `deploy_nightly.sh`; run only one of them.** Installs the nightly cron job on the VM (default 03:30 UTC ≈ 23:30 New York): runs `just pipeline` every night, logs to `data/logs/cron.log`; HN is fetched incrementally, so each night adds the day that just became 30 days old |
| `deploy_nightly.sh` + `nightly/workflow.yaml` | `just deploy-nightly`, `just nightly-run`, `just nightly-status` | **MS3 nightly data run, serverless:** Cloud Scheduler (03:30 UTC) → Cloud Workflows → Cloud Run Job `researchpulse-ingestion`, then (only if it succeeded) Cloud Run Job `researchpulse-preprocessing`, both as `trainer-sa`. Merging every night keeps the warehouse complete (preprocessing only merges `raw/LATEST`); training stays on demand (`just pipeline-vertex`). Replaces `install_cron.sh` |
| `eval_hn_filter.py` | `just eval-hn-sample`, `just eval-hn-score` | samples HN stories kept *and* rejected by the AI/ML filter for hand labelling, then reports precision / recall and the best `semantic_threshold` (Experiment 3 in `docs/experiments.md`) |
| `push_images.sh` | `just push-images` | builds all 7 images and pushes them to **Google Artifact Registry** as `:0.2.0` and `:<git sha>` (creates the repository if needed) |
| `compose_gar.sh` | `just pull-images`, `just run-gar` | runs docker compose with `docker-compose.gar.yml`, so the VM pulls images from GAR instead of building |
| `arxiv/download_arxiv_history.py`, `arxiv/enrich_arxiv_citations.py` | `just import-arxiv` imports their output | one-off scripts that made the arXiv history CSV (2023-09-01 → 2026-09-01) and its Semantic Scholar citation counts; see [`arxiv/README.md`](arxiv/README.md) |
| `sync_gcs.sh` | `just gcs-push`, `just gcs-pull` | manual copy between the local `data/` and the shared bucket `DATA_BUCKET` (minus the model cache, logs and ChromaDB files). The containers already pull / push their own files; use this once to create the bucket and seed it from an existing local run, or to copy everything to a laptop. `--dry-run` previews |

## GCP settings (`.env`)

```bash
GCP_PROJECT=unique-voice-511517-b8   # our project; any project with Artifact Registry + Storage APIs enabled
GCP_REGION=us-east1                  # same region as researchpulse-vm
GAR_REPO=researchpulse
DATA_BUCKET=gs://unique-voice-511517-b8-researchpulse-data/data   # shared data store of all containers
GOOGLE_APPLICATION_CREDENTIALS=/secrets/data-service-account.json # key in ./secrets/, mounted into the containers
```

One-time setup on the machine that runs the scripts:

```bash
gcloud auth login && gcloud config set project $GCP_PROJECT
gcloud services enable artifactregistry.googleapis.com storage.googleapis.com
```

The scripts run on the host with your `gcloud` login (pushing images, creating the bucket). The containers use the
`data-service-account` key instead (Storage Object Admin on the bucket; setup in `docs/setup_vm.md`). To pull images
on the VM (`just pull-images`), the VM's service account needs *Artifact Registry Reader*.
