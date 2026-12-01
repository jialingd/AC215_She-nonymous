"""Stage the rag query encoder for the api image build (MS5).

configs/pipeline.yaml -> rag.embedding_model names the encoder of the rag index. When it is our fine-tuned model
(a data path `models/embedding/<sid>/onnx`, exported by the embedding-tuner), this copies that folder from the
bucket into src/api-service/models/embedding/<sid>/onnx/, where the api Dockerfile bakes it into the image
(/opt/models/models/...), so a Cloud Run cold start does not download it. A fastembed hub model needs nothing here
(the Dockerfile downloads the base MiniLM itself).

    just stage-models                 # = uv run --project src/rag-indexer python scripts/stage_models.py
    scripts/push_images.sh runs it before every build, so a pushed api image always carries the encoder.

Needs DATA_BUCKET (.env or environment) and Application Default Credentials with read access to the bucket
(`gcloud auth application-default login`). Older staged models are removed, so only the configured one is baked.
Exit code 1 if the model is not in the bucket (export it first: just export-embedding-onnx <sid>).
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STAGED = REPO / "src" / "api-service"      # the staged copy lands in src/api-service/<model path>


def read_dotenv(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        k, sep, v = line.partition("=")
        if sep and not line.lstrip().startswith("#"):
            out[k.strip()] = v.strip().strip('"').strip("'")
    return out


def main() -> int:
    os.environ.setdefault("PIPELINE_CONFIG", str(REPO / "configs" / "pipeline.yaml"))
    bucket = os.environ.get("DATA_BUCKET") or read_dotenv(REPO / ".env").get("DATA_BUCKET", "")
    if bucket:
        os.environ["DATA_BUCKET"] = bucket
    from rp_common import load_config, remote
    from rp_common.embeddings import is_local_model

    model = load_config()["rag"]["embedding_model"]
    if not is_local_model(model):
        print(f"rag.embedding_model = {model}: a fastembed hub model, nothing to stage")
        return 0
    if not remote.enabled():
        print("set DATA_BUCKET (in .env) to stage the fine-tuned encoder from the bucket")
        return 1
    dest = STAGED / model
    for old in (STAGED / "models" / "embedding").glob("*"):  # bake only the configured model
        if old.is_dir() and old != dest.parent:
            shutil.rmtree(old)
    n = remote.pull(model, root=STAGED)  # skips files that are already current (same MD5)
    if not (dest / "model.onnx").is_file():
        print(f"{bucket}/{model}/model.onnx not found: export it first (just export-embedding-onnx <sid>)")
        return 1
    size = sum(f.stat().st_size for f in dest.iterdir()) / 1e6
    print(f"staged {model} ({n} files, {size:.0f} MB) -> {dest.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
