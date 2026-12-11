"""ResearchPulse training pipeline on Vertex AI Pipelines (KFP v2).

    resolve-snapshot -> preprocessing -> topic-model -> trends -> validate

Each step runs the SAME container image as `just run` (pushed by `just push-images`) through its ENTRYPOINT
(src/<service>/docker-entrypoint.sh -> `uv run python "$@"`), called as `-m <stage>.main --snapshot-id <sid>`;
the steps hand data to each other through the shared GCS bucket exactly like docker compose does
(rp_common.remote: pull inputs, push outputs + <stage>/LATEST). The pipeline only adds orchestration:
one snapshot id for all steps, ordering, per-step CPU / memory, the trainer-sa identity, and Cloud Logging.

    just pipeline-vertex                          # newest raw snapshot, images tagged with the current git sha
    just pipeline-vertex --snapshot-id 20261023T064636Z-158194   # re-run an exact data version
    just pipeline-vertex --experiments --wait     # also log the topic-model grid; block until finished
    just pipeline-vertex --compile-only           # only write researchpulse_pipeline.yaml (no GCP call)

Settings come from the repo's .env (GCP_PROJECT, GCP_REGION, GAR_REPO, DATA_BUCKET, ...) and can be overridden
with flags (python pipeline.py --help). Secrets are never put into the pipeline spec: the author-hash salt is read
by the preprocessing container itself from Secret Manager (see rp_common/secret_env.py).
"""
# no `from __future__ import annotations`: KFP reads the real type objects of component signatures

import argparse
import os
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from kfp import compiler, dsl

REPO = Path(__file__).resolve().parents[2]

# Per-step resources. Vertex AI picks the smallest machine type that fits (e.g. 8 CPU / 32 GB -> e2-standard-8).
# topic_model is the heavy step: it embeds new posts (cached by post_id in the bucket), fits UMAP + HDBSCAN on a
# 50k-post sample and assigns all ~300k warehouse posts. Raise these if a step is killed for running out of memory
# (Cloud Logging then shows "OOMKilled" / exit code 137).
RESOURCES = {
    "resolve-snapshot": {"cpu": "1", "memory": "4G"},
    "preprocessing": {"cpu": "2", "memory": "8G"},
    "topic-model": {"cpu": "4", "memory": "16G"},
    "trends": {"cpu": "2", "memory": "8G"},
    # MS5 validation gate: reads backtest.json, writes validation.json, moves trends/LATEST if every check passes
    "validate": {"cpu": "1", "memory": "4G"},
}
STEPS = tuple(RESOURCES)

# Machine family. With cpu / memory only, Vertex AI picks an E2 / N1 machine (quota
# aiplatform.googleapis.com/custom_model_training_cpus, which is 0 in our project -> RESOURCE_EXHAUSTED). The course
# quota is on the A2 family instead. An A2 machine always comes with an A100 GPU, so a step is put on A2 by asking for
# one A100: Vertex AI then picks a2-highgpu-1g (12 vCPU, 85 GB, 1 x A100 40 GB; quotas custom_model_training A2 CPUs +
# NVIDIA A100 GPUs). The stages do not use the GPU (fastembed / UMAP / HDBSCAN / the LSTM run on CPU); the A2 machine
# is only where the quota is. The cpu / memory limits above stay as minimums.
A2_ACCELERATOR = "NVIDIA_TESLA_A100"
A2_CHOICES = {"all": STEPS, "topic-model": ("topic-model",), "none": ()}  # --a2 / VERTEX_A2

# Prints the snapshot id every step will use: the pinned one or raw/LATEST, or a fresh re-run id when that is the
# raw data of the served model (rp_common/rerun.py: a re-run must never write into the served snapshot's folders).
RESOLVE_PY = """
import pathlib, sys
from rp_common.rerun import run_snapshot
pinned, out = sys.argv[1].strip(), pathlib.Path(sys.argv[2])
sid, why = run_snapshot(pinned)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(sid)
print("snapshot_id:", sid, f"({why})")
"""


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines of the repo's .env (comments and blank lines skipped). Only non-secret keys are used here."""
    out = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    return out


# gate_env: TRENDS_VALIDATION_<KEY> overrides for the validate step only (--gate-override, one run; recorded in
# validation.json), e.g. {"TRENDS_VALIDATION_MIN_PRECISION": "0.9"} to show that the gate rejects a model
def build_pipeline(registry: str, tag: str, env: dict[str, str], a2_steps=STEPS,
                   gate_env: dict[str, str] | None = None):
    """Return the @dsl.pipeline function with images, static env vars and machine family fixed at compile time.

    a2_steps: the steps that run on an A2 machine (one A100, see A2_ACCELERATOR); all others on E2 / N1."""

    # No `command` anywhere: every image's ENTRYPOINT is docker-entrypoint.sh (lecture pattern), which runs
    # `uv run python "$@"` with the arguments below. The pipeline only chooses the arguments.

    @dsl.container_component
    def resolve_snapshot(snapshot_id: str, resolved: dsl.OutputPath(str)):
        # python -c <script> <pinned id or ""> <output file>
        return dsl.ContainerSpec(image=f"{registry}/preprocessing:{tag}",
                                 args=["-c", RESOLVE_PY, snapshot_id, resolved])

    def stage(service: str, module: str, name: str | None = None):
        # python -m <stage>.main --snapshot-id <sid>: the id comes from resolve-snapshot at run time
        def component(snapshot_id: str):
            return dsl.ContainerSpec(image=f"{registry}/{service}:{tag}",
                                     args=["-m", module, "--snapshot-id", snapshot_id])
        component.__name__ = (name or service).replace("_", "-")
        return dsl.container_component(component)

    preprocessing = stage("preprocessing", "preprocessing.main")
    topic_model = stage("topic_model", "topic_model.main")
    trends = stage("trends", "trends.main")
    # same image as trends, module trends/validation.py: the gate between training and serving (MS5)
    validate = stage("trends", "trends.validation", name="validate")

    def configure(task, name: str, extra_env: dict[str, str] | None = None):
        task.set_display_name(name)
        task.set_caching_options(False)  # steps read/write the bucket, which KFP cannot see: never reuse a result
        task.set_cpu_limit(RESOURCES[name]["cpu"]).set_memory_limit(RESOURCES[name]["memory"])
        if name in a2_steps:
            task.set_accelerator_type(A2_ACCELERATOR).set_accelerator_limit(1)
        for k, v in {**env, **(extra_env or {})}.items():
            task.set_env_variable(k, v)
        return task

    @dsl.pipeline(name="researchpulse-training",
                  description="preprocessing -> topic model (BERTopic) -> trends (LSTM) -> gate on one data snapshot")
    def pipeline(snapshot_id: str = ""):
        r = configure(resolve_snapshot(snapshot_id=snapshot_id), "resolve-snapshot")
        sid = r.outputs["resolved"]
        p = configure(preprocessing(snapshot_id=sid), "preprocessing", {"REQUIRE_SECRETS": "1"})
        t = configure(topic_model(snapshot_id=sid), "topic-model").after(p)
        # trends writes trends/<sid>/ but not trends/LATEST; validate promotes it only if the model passes the gate
        tr = configure(trends(snapshot_id=sid), "trends", {"TRENDS_PROMOTE": "0"}).after(t)
        configure(validate(snapshot_id=sid), "validate", gate_env).after(tr)

    return pipeline


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def image_exists(ref: str) -> bool:
    r = subprocess.run(["gcloud", "artifacts", "docker", "images", "describe", ref, "--format=value(image_summary.digest)"],
                       capture_output=True, text=True)
    return r.returncode == 0


def main() -> int:
    dotenv = read_env_file(REPO / ".env")
    get = lambda k, d="": os.environ.get(k) or dotenv.get(k) or d  # noqa: E731

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--snapshot-id", default="", help="pin a raw snapshot id (default: raw/LATEST in the bucket)")
    ap.add_argument("--image-tag", default=git_sha(), help="image tag to run (default: current git short sha)")
    ap.add_argument("--project", default=get("GCP_PROJECT"),
                    help="project that owns the data bucket, the images and the secrets (GCP_PROJECT)")
    ap.add_argument("--region", default=get("GCP_REGION", "us-east1"), help="Artifact Registry region (GCP_REGION)")
    # The pipeline may RUN in another project than the one that holds data / images / secrets, e.g. a teammate's
    # project with Vertex AI training quota. Its job service account then needs read access to the images and the
    # secrets and read/write on the bucket in --project (see src/ml-workflow/README.md, "Running in another project").
    ap.add_argument("--vertex-project", default=get("VERTEX_PROJECT"),
                    help="project where the Vertex AI pipeline runs and is billed (default: --project)")
    ap.add_argument("--vertex-region", default=get("VERTEX_REGION"),
                    help="Vertex AI region with training quota (default: --region)")
    ap.add_argument("--repo", default=get("GAR_REPO", "researchpulse"), help="Artifact Registry repository")
    ap.add_argument("--data-bucket", default=get("DATA_BUCKET"), help="gs://<bucket>/<prefix> shared by all stages")
    ap.add_argument("--service-account", default=get("VERTEX_SA"),
                    help="job identity (VERTEX_SA); default: trainer-sa@<vertex project>.iam.gserviceaccount.com")
    ap.add_argument("--salt-secret", default="author-hash-salt",
                    help="Secret Manager secret holding AUTHOR_HASH_SALT ('' = do not use Secret Manager)")
    ap.add_argument("--experiments", action="store_true", help="TOPIC_EXPERIMENTS=1: also log the topic-model grid")
    ap.add_argument("--a2", choices=sorted(A2_CHOICES), default=get("VERTEX_A2", "all"),
                    help="steps on A2 machines (1 x A100, course quota): all (default), topic-model, or none "
                         "(E2 / N1, needs custom_model_training_cpus quota); also VERTEX_A2 in .env")
    ap.add_argument("--compile-only", action="store_true", help="write the pipeline spec and stop (no GCP calls)")
    ap.add_argument("--gate-override", action="append", default=[], metavar="KEY=VALUE",
                    help="change one threshold of trends.validation for this run only, e.g. min_precision=0.9 "
                         "(repeatable; recorded in validation.json)")
    ap.add_argument("--output", default="researchpulse_pipeline.yaml", help="compiled pipeline spec path")
    ap.add_argument("--wait", action="store_true", help="block until the run finishes and exit with its status")
    a = ap.parse_args()

    if not a.project or not a.data_bucket.startswith("gs://"):
        print("set GCP_PROJECT and DATA_BUCKET=gs://... in .env (or pass --project / --data-bucket)")
        return 2
    registry = f"{a.region}-docker.pkg.dev/{a.project}/{a.repo}"
    vproject, vregion = a.vertex_project or a.project, a.vertex_region or a.region
    sa = a.service_account or f"trainer-sa@{vproject}.iam.gserviceaccount.com"
    bucket_name = a.data_bucket[len("gs://"):].split("/", 1)[0]
    pipeline_root = f"gs://{bucket_name}/vertex-pipelines"

    # Static environment of every step: same variables docker-compose passes from .env, minus secrets and keys.
    env = {
        "DATA_BUCKET": a.data_bucket,
        "GCP_PROJECT": a.project,
        "GIT_COMMIT": a.image_tag,          # recorded in every manifest's code_version
        "IMAGE_VERSION": a.image_tag,
        "EMBEDDING_BACKEND": get("EMBEDDING_BACKEND", "fastembed"),
        "TOPIC_EXPERIMENTS": "1" if a.experiments else "0",
    }
    # W&B in topic_model / trends: the key is read from Secret Manager by the step itself (rp_common/tracking.py);
    # if the secret does not exist the steps just log a warning and run without W&B
    env["WANDB_PROJECT"] = get("WANDB_PROJECT", "researchpulse")
    env["WANDB_API_KEY_SECRET"] = f"projects/{a.project}/secrets/wandb-api-key/versions/latest"
    if a.salt_secret:
        env["AUTHOR_HASH_SALT_SECRET"] = f"projects/{a.project}/secrets/{a.salt_secret}/versions/latest"

    gate_env = {}
    for item in a.gate_override:
        key, sep, value = item.partition("=")
        if not sep or not re.fullmatch(r"[a-z_]+", key.strip()) or not value.strip():
            print(f"--gate-override expects KEY=VALUE with a key of trends.validation, got {item!r}")
            return 2
        gate_env[f"TRENDS_VALIDATION_{key.strip().upper()}"] = value.strip()
    if gate_env:
        print(f"validation thresholds overridden for this run: {gate_env}")
    a2_steps = A2_CHOICES[a.a2]
    compiler.Compiler().compile(build_pipeline(registry, a.image_tag, env, a2_steps, gate_env), a.output)
    print(f"compiled {a.output}  (images {registry}/<service>:{a.image_tag})")
    print("machines: " + ", ".join(f"{s}={'A2 (1 x A100)' if s in a2_steps else 'E2/N1'}" for s in STEPS))
    if a.compile_only:
        return 0

    missing = [s for s in ("preprocessing", "topic_model", "trends")
               if not image_exists(f"{registry}/{s}:{a.image_tag}")]
    if missing:
        print(f"images not found for tag {a.image_tag}: {', '.join(missing)}. Push them first (just push-images on "
              f"this commit) or pass --image-tag <tag that exists>.")
        return 1

    from google.cloud import aiplatform

    job_id = f"researchpulse-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"
    print(f"runs in {vproject} / {vregion} as {sa}; data, images and secrets from {a.project}")
    aiplatform.init(project=vproject, location=vregion)
    job = aiplatform.PipelineJob(
        display_name=f"researchpulse-{a.snapshot_id or 'latest'}",
        template_path=a.output,
        job_id=job_id,
        pipeline_root=pipeline_root,
        parameter_values={"snapshot_id": a.snapshot_id},
        enable_caching=False,
        labels={"image_tag": re.sub(r"[^a-z0-9_-]", "-", a.image_tag.lower())[:63], "app": "researchpulse"},
    )
    job.submit(service_account=sa)
    print(f"submitted {job_id} as {sa}")
    print(f"console: https://console.cloud.google.com/vertex-ai/locations/{vregion}/pipelines/runs/{job_id}"
          f"?project={vproject}")
    if a.wait:
        job.wait()
        print("state:", job.state)
        return 0 if job.state.name == "PIPELINE_STATE_SUCCEEDED" else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
