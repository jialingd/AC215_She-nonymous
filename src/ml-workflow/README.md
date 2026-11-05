# ML Workflow: Vertex AI training pipeline

`pipeline.py` compiles a Kubeflow (KFP v2) pipeline and submits it to Vertex AI Pipelines:

```
resolve-snapshot -> preprocessing -> topic-model -> trends
```

| Step | Image | What it does |
|---|---|---|
| resolve-snapshot | preprocessing | picks the data version: `--snapshot-id`, or `raw/LATEST` in the bucket |
| preprocessing | preprocessing | `raw/<sid>` -> `processed/<sid>/` + `warehouse/posts.parquet` (salt from Secret Manager) |
| topic-model | topic_model | BERTopic (embeddings, UMAP, HDBSCAN) -> `topics/<sid>/` |
| trends | trends | LSTM ranking + backtest -> `trends/<sid>/` |

The pipeline only orchestrates: each step runs the same image and entrypoint as `just run`, and the steps hand data to
each other through the shared bucket (`DATA_BUCKET`), exactly like docker compose. One snapshot id is passed to every
step; caching is off because KFP cannot see the bucket. Data collection is not part of this pipeline: the nightly
Cloud Run jobs (`just deploy-nightly`) collect and merge new posts into the warehouse every night.

## Run

```bash
just push-images                                  # once per code change (images tagged :<git sha> and :0.3.0)
just pipeline-vertex --compile-only               # write researchpulse_pipeline.yaml, no GCP call
just pipeline-vertex --image-tag <tag> --wait     # submit and wait; --snapshot-id <sid> pins a data version
cd src/ml-workflow && uv run pytest -q            # tests (compile only)
```

`--image-tag` defaults to the current git sha; pass the tag you last pushed if only client code changed since.

## Machines and quota

Per-step CPU / memory are in `RESOURCES` (peak 4 vCPU / 16 GB, steps run one after another). `--a2` (or `VERTEX_A2`)
chooses the machine family:

| `--a2` | Machines | Quota needed |
|---|---|---|
| `none` | E2 / N1, smallest that fits cpu / memory | `custom_model_training_cpus` >= 4 |
| `topic-model` | A2 (1 x A100) for topic-model only | the above + A2 CPUs + 1 A100 GPU |
| `all` (default) | A2 (1 x A100) for every step | A2 CPUs + `custom_model_training_nvidia_a100_gpus` >= 1 |

A failure before the container starts with `RESOURCE_EXHAUSTED: ... <metric>` means that quota is missing in the region.

## Running in another project

When the Vertex AI quota is in a different project (e.g. a teammate's), the pipeline can run there while the data
bucket, images and secrets stay in `GCP_PROJECT`. In `.env`:

```bash
VERTEX_PROJECT=<project with the quota>
VERTEX_REGION=<region of that quota>     # empty = GCP_REGION
VERTEX_A2=none                           # if the quota is plain CPUs (E2 / N1)
```

Then once `just setup-vertex-project` (or, when the two projects have different owners: their Owner runs `just setup-vertex-project vertex`, our Owner `just setup-vertex-project data`) (creates `trainer-sa` in that project and grants it the bucket, the images and
the secrets of `GCP_PROJECT`; details in `scripts/setup_vertex_project.sh`) and run as above. The job runs and is billed
in `VERTEX_PROJECT`; outputs land in our bucket as usual.
