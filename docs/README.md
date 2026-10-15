# docs/

| Document | Contents |
|---|---|
| [architecture.md](architecture.md) | app design from Lecture 12: solution architecture (Process / Execution / State) and technical architecture (containers, ports, GCP services), with diagrams and a checklist |
| [pipeline.md](pipeline.md) | stage-by-stage pipeline design and the exact run commands |
| [data_versioning.md](data_versioning.md) | snapshot IDs, manifests, `LATEST` pointers, reproducing a run, optional DVC + GCS |
| [experiments.md](experiments.md) | datasets, baseline models, hyperparameter grid, backtest results, next steps |
| [rag.md](rag.md) | RAG design and an end-to-end query → retrieved-context example |
| [setup_vm.md](setup_vm.md) | GCP VM creation, setup, running, daily cron, cost control, troubleshooting |
| `evidence/` | logs, manifests, `docker compose ps`, sample input → output and screenshots from real runs |

## evidence/

| Folder | Run |
|---|---|
| `20261013T191658Z-eb705d/` | Docker run on the GCP VM `researchpulse-vm`, real Hacker News data, MiniLM embeddings |
| `local-offline-sample_20261013T182521Z-fe0185/` | offline run with the synthetic sample and the TF-IDF backend (`just local`) |
| `screenshots/` | the running app (dashboard, topic detail, researcher view, search) |

New evidence: `just run && just evidence`, then commit `docs/evidence/<sid>/`.
