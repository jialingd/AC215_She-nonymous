# scripts/

Helper scripts. Most of them are wrapped by a `just` target (just lists everything).

| Script | just recipe | What it does |
|---|---|---|
| `make_sample_data.py` | `just sample-data` | regenerates the **synthetic** sample in `data/sample/`: one file per source (HN, arXiv, Kaggle, Hugging Face, Google Trends) plus `kb/conference_papers_sample.jsonl` for RAG; 8 topics (3 growing, 4 flat, 1 fading), seed 215 |
| `run_local.sh` | `just local` | runs pipeline stages without Docker, each in its own uv venv (`scripts/run_local.sh preprocessing topic_model` for selected stages) |
| `collect_evidence.sh` | `just evidence` | copies logs, manifests and key outputs of the latest run into `docs/evidence/<sid>/` |
| `install_cron.sh` | `just schedule` | installs the nightly cron job on the VM (default 03:30 UTC ≈ 23:30 New York): runs `just pipeline` every night, logs to `data/logs/cron.log`; HN is fetched incrementally, so each night adds the day that just became 30 days old |
| `eval_hn_filter.py` | `just eval-hn-sample`, `just eval-hn-score` | samples HN stories kept *and* rejected by the AI/ML filter for hand labelling, then reports precision / recall and the best `semantic_threshold` (Experiment 3 in `docs/experiments.md`) |
| `push_images.sh` | `just push-images` | builds all 7 images and pushes them to **Google Artifact Registry** as `:0.2.0` and `:<git sha>` (creates the repository if needed) |
| `compose_gar.sh` | `just pull-images`, `just run-gar` | runs docker compose with `docker-compose.gar.yml`, so the VM pulls images from GAR instead of building |
| `sync_gcs.sh` | `just gcs-push`, `just gcs-pull` | syncs versioned data and model artifacts (`data/` minus caches, logs and the sample) with a **GCS bucket** (creates it if needed); add `--dry-run` to preview |

## GCP settings (`.env`)

```bash
GCP_PROJECT=unique-voice-511517-b8   # our project; any project with Artifact Registry + Storage APIs enabled
GCP_REGION=us-east1                  # same region as researchpulse-vm
GAR_REPO=researchpulse
GCS_BUCKET=                          # default: <GCP_PROJECT>-researchpulse-data
```

One-time setup on the machine that runs the scripts:

```bash
gcloud auth login && gcloud config set project $GCP_PROJECT
gcloud services enable artifactregistry.googleapis.com storage.googleapis.com
```

On the VM, the default compute service account needs *Artifact Registry Reader* (to pull) and
*Storage Object Admin* on the bucket (to sync). Alternatively, run `gcloud auth login` on the VM.
