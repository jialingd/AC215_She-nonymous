# Tests src/ml-workflow/pipeline.py by compiling the pipeline spec only: no GCP call, no Docker.
# Run: cd src/ml-workflow && uv run pytest -q
"""The compiled Vertex AI pipeline: step order, one snapshot id for all steps, resources, no secrets, no caching."""
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pipeline  # noqa: E402

REGISTRY = "us-east1-docker.pkg.dev/proj/researchpulse"
ENV = {"DATA_BUCKET": "gs://b/data", "GCP_PROJECT": "proj", "GIT_COMMIT": "abc1234",
       "AUTHOR_HASH_SALT_SECRET": "projects/proj/secrets/author-hash-salt/versions/latest"}


@pytest.fixture(scope="module")
def spec(tmp_path_factory):
    out = tmp_path_factory.mktemp("spec") / "p.yaml"
    from kfp import compiler

    compiler.Compiler().compile(pipeline.build_pipeline(REGISTRY, "abc1234", ENV), str(out))
    return yaml.safe_load(out.read_text())


@pytest.mark.smoke
def test_compiles_with_five_steps(spec):
    assert set(spec["root"]["dag"]["tasks"]) == {"resolve-snapshot", "preprocessing", "topic-model", "trends", "validate"}


@pytest.mark.parametrize("task, upstream", [
    ("preprocessing", {"resolve-snapshot"}),
    ("topic-model", {"resolve-snapshot", "preprocessing"}),
    ("trends", {"resolve-snapshot", "topic-model"}),
    ("validate", {"resolve-snapshot", "trends"}),
])
def test_step_order(spec, task, upstream):
    assert set(spec["root"]["dag"]["tasks"][task].get("dependentTasks", [])) == upstream


@pytest.mark.parametrize("task", ["preprocessing", "topic-model", "trends", "validate"])
def test_every_stage_gets_the_resolved_snapshot_id(spec, task):
    src = spec["root"]["dag"]["tasks"][task]["inputs"]["parameters"]["snapshot_id"]["taskOutputParameter"]
    assert src == {"outputParameterKey": "resolved", "producerTask": "resolve-snapshot"}


@pytest.mark.parametrize("executor, image, cpu, memory", [
    ("exec-preprocessing", "preprocessing", "2", "8G"),
    ("exec-topic-model", "topic_model", "4", "16G"),
    ("exec-trends", "trends", "2", "8G"),
    ("exec-validate", "trends", "1", "4G"),
])
def test_images_and_resources(spec, executor, image, cpu, memory):
    c = spec["deploymentSpec"]["executors"][executor]["container"]
    assert c["image"] == f"{REGISTRY}/{image}:abc1234"
    assert c["resources"]["resourceCpuLimit"] == cpu and c["resources"]["resourceMemoryLimit"] == memory


def test_only_preprocessing_requires_secrets_and_no_secret_value_is_in_the_spec(spec):
    envs = {k: {e["name"]: e["value"] for e in v["container"].get("env", [])}
            for k, v in spec["deploymentSpec"]["executors"].items()}
    assert envs["exec-preprocessing"]["REQUIRE_SECRETS"] == "1"
    assert all("REQUIRE_SECRETS" not in e for k, e in envs.items() if k != "exec-preprocessing")
    assert "AUTHOR_HASH_SALT" not in {n for e in envs.values() for n in e}  # only the *_SECRET reference


def test_read_env_file_skips_comments_and_quotes(tmp_path):
    f = tmp_path / ".env"
    f.write_text('# comment\nGCP_PROJECT="proj"\n\nDATA_BUCKET=gs://b/data\nBROKEN LINE\n')
    assert pipeline.read_env_file(f) == {"GCP_PROJECT": "proj", "DATA_BUCKET": "gs://b/data"}


# Lecture pattern: the pipeline sets no `command`, so the image ENTRYPOINT (docker-entrypoint.sh -> uv run python "$@")
# runs; the pipeline only passes `-m <stage>.main --snapshot-id <sid>`.
@pytest.mark.parametrize("executor, module", [
    ("exec-preprocessing", "preprocessing.main"),
    ("exec-topic-model", "topic_model.main"),
    ("exec-trends", "trends.main"),
    ("exec-validate", "trends.validation"),
])
def test_stages_use_the_image_entrypoint_with_module_and_snapshot_args(spec, executor, module):
    c = spec["deploymentSpec"]["executors"][executor]["container"]
    assert "command" not in c
    assert c["args"] == ["-m", module, "--snapshot-id", "{{$.inputs.parameters['snapshot_id']}}"]


def test_resolve_snapshot_runs_python_inline_through_the_entrypoint(spec):
    c = spec["deploymentSpec"]["executors"]["exec-resolve-snapshot"]["container"]
    assert "command" not in c and c["args"][0] == "-c" and "resolve_snapshot" in c["args"][1]


def _accelerators(spec):
    out = {}
    for k, v in spec["deploymentSpec"]["executors"].items():
        acc = v["container"].get("resources", {}).get("accelerator") or {}
        out[k] = (acc.get("resourceType") or acc.get("type"), str(acc.get("resourceCount") or acc.get("count") or ""))
    return out


# Default: every step asks for one A100 -> Vertex AI runs it on an A2 machine (the family our quota is on).
def test_all_steps_run_on_a2_by_default(spec):
    assert set(_accelerators(spec).values()) == {(pipeline.A2_ACCELERATOR, "1")}


# --a2 topic-model: only the heavy step on A2; --a2 none: no accelerator anywhere (E2 / N1 from cpu / memory).
@pytest.mark.parametrize("choice, on_a2", [("topic-model", {"exec-topic-model"}), ("none", set())])
def test_a2_choice_selects_the_steps(tmp_path, choice, on_a2):
    from kfp import compiler

    out = tmp_path / "p.yaml"
    compiler.Compiler().compile(pipeline.build_pipeline(REGISTRY, "abc1234", ENV, pipeline.A2_CHOICES[choice]), str(out))
    acc = _accelerators(yaml.safe_load(out.read_text()))
    assert {k for k, (typ, _) in acc.items() if typ} == on_a2


# MS5: the trends step leaves trends/LATEST alone; the validate step (the gate) is the only one that moves it.
def test_trends_defers_promotion_to_the_validate_step(spec):
    envs = {k: {e["name"]: e["value"] for e in v["container"].get("env", [])}
            for k, v in spec["deploymentSpec"]["executors"].items()}
    assert envs["exec-trends"]["TRENDS_PROMOTE"] == "0"
    assert "TRENDS_PROMOTE" not in envs["exec-validate"]

# Retrain's gate_override input: thresholds changed for one run reach the validate step only.
def test_gate_overrides_reach_only_the_validate_step(tmp_path):
    from kfp import compiler

    out = tmp_path / "p.yaml"
    gate = {"TRENDS_VALIDATION_MIN_PRECISION": "0.9"}
    compiler.Compiler().compile(pipeline.build_pipeline(REGISTRY, "abc1234", ENV, gate_env=gate), str(out))
    envs = {k: {e["name"]: e["value"] for e in v["container"].get("env", [])}
            for k, v in yaml.safe_load(out.read_text())["deploymentSpec"]["executors"].items()}
    assert envs["exec-validate"]["TRENDS_VALIDATION_MIN_PRECISION"] == "0.9"
    assert all("TRENDS_VALIDATION_MIN_PRECISION" not in e for k, e in envs.items() if k != "exec-validate")
