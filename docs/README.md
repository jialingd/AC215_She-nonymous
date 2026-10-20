# docs/

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | app design from Lecture 12: solution architecture (Process / Execution / State) and technical architecture (containers, ports, GCP services), with diagrams and a checklist |
| [pipeline.md](pipeline.md) | stage-by-stage pipeline design and the exact run commands |
| [data_versioning.md](data_versioning.md) | snapshot IDs, manifests, `LATEST` pointers, reproducing a run, optional DVC + GCS |
| [experiments.md](experiments.md) | datasets, topic model, LSTM trend model vs baselines, HN filter evaluation, next steps |
| [rag.md](rag.md) | RAG design and how to get an end-to-end query → retrieved-context example |
| [setup_vm.md](setup_vm.md) | GCP VM creation, setup, running, nightly cron, cost control, troubleshooting |
| `evidence/` | logs, manifests, `docker compose ps`, sample input → output and screenshots from real runs |

## evidence/

| Folder | Run |
|---|---|
| `20261013T191658Z-eb705d/` | Docker run on the GCP VM `researchpulse-vm`, real Hacker News data, MiniLM embeddings. **Earlier collector and model:** 15 HN keyword queries, stories + comments, last 35 days (before the AI/ML filter, the 3-year lagged window and the popularity tiers) and `trends-baseline-v0.2` (before the LSTM). Kept as the first end-to-end evidence; superseded by the next run. |
| `20261018T195109Z-3cdfed/` | Docker run on the VM after the full history was imported: HN 45,657 + arXiv 217,771 posts (263,428), fast topic model, LSTM (precision@5 0.704). The Hugging Face collector was not in the pipeline yet (`not_implemented` in the logs). |
| `20261020T064206Z-05709d/` | Latest run (images of commit `663ebae`): the Hugging Face Daily Papers history (17,337 papers) is in the warehouse as an attention signal only, not as volume, and left out of the topic fit; LSTM precision@5 0.676 (`backtest.json`). Contains the per-stage logs, `manifests/` (data version of every stage), a small input → output sample (`sample_input_raw.json`, `sample_output_processed_posts.csv`), `retrieval_examples.json` (RAG), `trends.json` and `docker_compose_ps.txt`. |
| `screenshots/` | the running app, `docker compose ps -a` on the VM, Swagger, the shared bucket and Artifact Registry (re-taken after the 2026-10-20 run, snapshot `20261020T064206Z-05709d`) |

New evidence: `just run && just evidence`, then commit `docs/evidence/<sid>/`.
