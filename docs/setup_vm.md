# Virtual environment setup (GCP Compute Engine VM)

The VM is where the containers run for MS2 and where the screenshot of running instances comes from.

## 1. Create the VM (already done for our team)

| Setting | Value |
|---|---|
| Project | `researchpulse` (ID `unique-voice-511517-b8`), billing account with the $300 free-trial credit |
| Name / zone | `researchpulse-vm` / `us-east1-b` |
| Machine | `e2-standard-2` (2 vCPU, 8 GB), about $0.07/h. **Stop it when you're not using it** |
| Boot disk | Ubuntu 24.04 LTS, 50 GB balanced PD |
| Firewall | "Allow HTTP" checked (port 80). Port 8080 is opened in step 4 |
| Startup script | installs Docker Engine + Compose plugin, git, just, uv (shown below) |

The same VM can be created from the CLI:

```bash
gcloud compute instances create researchpulse-vm \
  --project=unique-voice-511517-b8 --zone=us-east1-b --machine-type=e2-standard-2 \
  --image-family=ubuntu-2404-lts-amd64 --image-project=ubuntu-os-cloud \
  --boot-disk-size=50GB --boot-disk-type=pd-balanced --tags=http-server \
  --metadata=startup-script='#!/bin/bash
if ! command -v docker >/dev/null 2>&1; then
  apt-get update -y && apt-get install -y git just curl
  curl -fsSL https://get.docker.com | sh
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh
  systemctl enable --now docker
fi'
```

## 2. Connect and check the tools

In the console, open Compute Engine → VM instances and click **SSH** next to `researchpulse-vm`. You can also connect from your laptop with `gcloud compute ssh researchpulse-vm --zone us-east1-b`.

```bash
docker --version && docker compose version && uv --version && git --version
sudo usermod -aG docker $USER      # once; then close the SSH window and reconnect
docker run --rm hello-world
```

If `docker` is not found, the startup script is still running. Wait 2–3 minutes, or check its progress with `sudo journalctl -u google-startup-scripts -f`.

**Already-created VM:** install the command runner once with `sudo apt-get install -y just` (run `just` to list all commands).

## 3. Get the code and configure

```bash
git clone https://github.com/<org>/<repo>.git researchpulse
cd researchpulse && git checkout milestone2-template
just setup        # creates .env
nano .env         # set AUTHOR_HASH_SALT; add HF_TOKEN, GEMINI_API_KEY when needed
```

## 4. Run

```bash
just run                 # builds 7 images, runs the pipeline, starts chromadb + api + frontend
docker compose ps -a     # pipeline containers: "Exited (0)", api/frontend/chromadb: "Up"  ← screenshot this
just evidence            # docs/evidence/<snapshot_id>/ (commit it)
```

The first run backfills 3 years of Hacker News (about 30 to 60 minutes for ingestion) and then trains the LSTM on that history.

To view the app, use either option.

**SSH tunnel (no firewall change):**

```bash
gcloud compute ssh researchpulse-vm --zone us-east1-b -- -L 8080:localhost:8080 -L 8000:localhost:8000
```

Then open http://localhost:8080.

**Open port 8080 to your IP only:**

```bash
gcloud compute firewall-rules create allow-rp-8080 --project=unique-voice-511517-b8 \
  --allow=tcp:8080 --target-tags=http-server --source-ranges=$(curl -s ifconfig.me)/32
```

Then open `http://<VM external IP>:8080`.

## 5. Nightly collection (grows the time series)

```bash
cd ~/researchpulse
just schedule            # installs a cron job: every night at 03:30 UTC (≈ 23:30 New York) runs `just pipeline`
crontab -l               # check it
tail -f data/logs/cron.log
```

The HN collector is incremental: the first run backfills the past 3 years (up to 30 days ago), and each night only the day that has just turned 30 days old is added (weekends included). Change the time with `CRON_TIME="0 4 * * *" just schedule`; remove the job with `crontab -e`. The VM must be running at that time for the job to fire.

## 6. Cost control

- Stop the VM when you're not using it: console ⋮ → **Stop**, or `gcloud compute instances stop researchpulse-vm --zone us-east1-b`. A stopped VM only pays for the disk, about $5/month.
- Set a budget alert under Billing → Budgets & alerts, for example $50.
- Files under `data/` are created by containers running as root. To delete them, use `just reset-data` (runs the delete inside a container) or `sudo rm -rf data/<dir>`.

## 7. Troubleshooting

| Symptom | Fix |
|---|---|
| `permission denied … docker.sock` | `sudo usermod -aG docker $USER`, then reconnect SSH |
| `chromadb/chroma:<tag> not found` | set `CHROMA_IMAGE_TAG` in `.env` to the version in `src/rag-indexer/uv.lock` (`grep -A1 'name = "chromadb"' src/rag-indexer/uv.lock`), or `latest` |
| `uv sync --locked` fails during build | the lock file is stale: run `just lock` and rebuild |
| topic_model is slow on its first run | it downloads the MiniLM model (~90 MB) to `data/.model_cache` once; UMAP/numba JIT takes ~20 s |
| `ingestion` logs `collector not implemented yet -> skipped` | expected for arXiv / Hugging Face / Google Trends until their collectors are merged |
| `ingestion` logs `hackernews collection failed` | the Algolia API was unreachable; rows written before the failure are kept, the rest is fetched on the next run |
| `rag` logs `knowledge base is empty` | no paper files in `data/kb/raw/` yet; add them (see `data/kb/raw/README.md`) and run `docker compose up -d chromadb && docker compose run --rm --no-deps rag` |
| `trends` logs `LSTM not available … ranking by rule_score` | not enough history yet to train the LSTM (`min_train_sequences`); it switches over automatically once there is |
| API returns 503 "No 'trends' data yet" | the pipeline has not finished, or a stage failed: `docker compose ps -a` (look for non-zero exit codes) |
| Out of memory while building or fitting | `docker compose build --parallel 1`, or temporarily resize the VM to e2-standard-4 |
