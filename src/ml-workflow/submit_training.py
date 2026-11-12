"""Run ONE training stage (trends, topic_model or embedding) as a Vertex AI custom job on a pinned data snapshot.

    just train-vertex --snapshot-id 20261023T064636Z-158194                 # trends (LSTM + baselines)
    just train-vertex --stage topic_model --snapshot-id <sid> --wait
    just train-vertex --stage embedding --snapshot-id <rag sid> --wait      # fine-tune the MiniLM retrieval encoder
    just train-vertex --snapshot-id <sid> --env TRENDS_EXPERIMENT=lstm-no-hf --env TRENDS_LSTM_USE_HF=0

(= cd src/ml-workflow && uv run python submit_training.py ...)

Same image and entrypoint as docker compose and the Vertex pipeline (pipeline.py): the job runs
'python -m <stage>.main --snapshot-id <sid>' in the image pushed by 'just push-images', as trainer-sa, CPU only.
Reproducible: the snapshot id pins the input data version (manifests), the image tag pins the code
(default: current git short sha), configs/pipeline.yaml is baked into that image.
The stage pulls its inputs from DATA_BUCKET and pushes trends/<sid>/ (incl. lstm.npz) back, exactly like a local run.

W&B: the API key never goes into the job spec. The job gets WANDB_API_KEY_SECRET (a Secret Manager resource name)
and reads the key itself with trainer-sa (needs roles/secretmanager.secretAccessor on that secret). Create it once:
    printf %s "$WANDB_API_KEY" | gcloud secrets create wandb-api-key --data-file=-
Without that secret the job still runs and only writes experiments/*.jsonl.
"""

import argparse
import os
import re
import sys

from pipeline import REPO, git_sha, image_exists, read_env_file

# stage -> (image name pushed by push_images.sh, python module, default machine)
STAGES = {
    "trends": ("trends", "trends.main", "e2-standard-4"),
    "topic_model": ("topic_model", "topic_model.main", "e2-highmem-4"),
    # fine-tuning of the MiniLM retrieval encoder (src/embedding-tuner): CPU is enough for the default 20k pairs
    "embedding": ("embedding_tuner", "embtune.main", "e2-standard-8"),
}


def main() -> int:
    dotenv = read_env_file(REPO / ".env")
    get = lambda k, d="": os.environ.get(k) or dotenv.get(k) or d  # noqa: E731

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=sorted(STAGES), default="trends")
    ap.add_argument("--snapshot-id", required=True, help="data version to train on (e.g. cat data/topics/LATEST)")
    ap.add_argument("--image-tag", default=git_sha(), help="image tag to run (default: current git short sha)")
    ap.add_argument("--project", default=get("GCP_PROJECT"))
    ap.add_argument("--region", default=get("GCP_REGION", "us-east1"))
    ap.add_argument("--repo", default=get("GAR_REPO", "researchpulse"), help="Artifact Registry repository")
    ap.add_argument("--data-bucket", default=get("DATA_BUCKET"))
    ap.add_argument("--service-account", default="", help="default: trainer-sa@<project>.iam.gserviceaccount.com")
    ap.add_argument("--machine-type", default="", help="default: e2-standard-4 (trends) / e2-highmem-4 (topic_model) / e2-standard-8 (embedding)")
    ap.add_argument("--wandb-secret", default="wandb-api-key",
                    help="Secret Manager secret with the W&B API key ('' = no W&B in the job)")
    ap.add_argument("--wandb-project", default=get("WANDB_PROJECT", "researchpulse"))
    ap.add_argument("--wandb-entity", default=get("WANDB_ENTITY"))
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                    help="extra environment variable for the job, e.g. TRENDS_EXPERIMENT=logreg-embargo")
    ap.add_argument("--wait", action="store_true", help="block until the job finishes and exit with its status")
    ap.add_argument("--vertex-project", default=get("VERTEX_PROJECT"), help="project where the job runs (default: --project)")
    ap.add_argument("--vertex-region", default=get("VERTEX_REGION"), help="default: --region")
    a = ap.parse_args()

    if not a.project or not a.data_bucket.startswith("gs://"):
        print("set GCP_PROJECT and DATA_BUCKET=gs://... in .env (or pass --project / --data-bucket)")
        return 2
    image_name, module, default_machine = STAGES[a.stage]
    image = f"{a.region}-docker.pkg.dev/{a.project}/{a.repo}/{image_name}:{a.image_tag}"
    if not image_exists(image):
        print(f"image not found: {image}. Push it first (just push-images on this commit) or pass --image-tag.")
        return 1
    vp = a.vertex_project or a.project
    vr = a.vertex_region or a.region
    sa = a.service_account or get("VERTEX_SA") or f"trainer-sa@{vp}.iam.gserviceaccount.com"
    bucket_name = a.data_bucket[len("gs://"):].split("/", 1)[0]

    env = {
        "DATA_BUCKET": a.data_bucket,
        "GCP_PROJECT": a.project,
        "GIT_COMMIT": a.image_tag,  # recorded in the manifest's code_version and in the W&B config
        "IMAGE_VERSION": a.image_tag,
        "EMBEDDING_BACKEND": get("EMBEDDING_BACKEND", "fastembed"),
        "WANDB_PROJECT": a.wandb_project,
        "WANDB_TAGS": "vertex-custom-job",
    }
    if a.wandb_entity:
        env["WANDB_ENTITY"] = a.wandb_entity
    if a.wandb_secret:
        env["WANDB_API_KEY_SECRET"] = f"projects/{a.project}/secrets/{a.wandb_secret}/versions/latest"
    for kv in a.env:
        k, sep, v = kv.partition("=")
        if not sep or k.upper().endswith(("_KEY", "TOKEN", "SALT")):
            print(f"--env {k}: use KEY=VALUE, and never pass secrets this way (they show in the console)")
            return 2
        env[k] = v

    from google.cloud import aiplatform

    aiplatform.init(project=vp, location=vr, staging_bucket=f"gs://{bucket_name}/vertex-staging")
    job = aiplatform.CustomJob(
        display_name=f"researchpulse-{a.stage.replace('_', '-')}-{a.snapshot_id}",
        worker_pool_specs=[{
            "machine_spec": {"machine_type": a.machine_type or default_machine},  # CPU only
            "replica_count": 1,
            "container_spec": {
                "image_uri": image,
                # no command: the image's ENTRYPOINT (docker-entrypoint.sh) runs 'uv run python "$@"'
                "args": ["-m", module, "--snapshot-id", a.snapshot_id],
                "env": [{"name": k, "value": v} for k, v in env.items()],
            },
        }],
        labels={"app": "researchpulse", "stage": a.stage.replace("_", "-"),
                "image_tag": re.sub(r"[^a-z0-9_-]", "-", a.image_tag.lower())[:63]},
    )
    print(f"submitting {a.stage} on snapshot {a.snapshot_id}\n  image: {image}\n  as:    {sa}")
    job.submit(service_account=sa)
    print(f"job: {job.resource_name}")
    print(f"console: https://console.cloud.google.com/vertex-ai/training/custom-jobs?project={vp}")
    if a.wait:
        import time
        while job.state.name in ("JOB_STATE_QUEUED", "JOB_STATE_PENDING", "JOB_STATE_RUNNING"):
            time.sleep(30)
            print("state:", job.state.name, flush=True)
        print("state:", job.state.name)
        return 0 if job.state.name == "JOB_STATE_SUCCEEDED" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
