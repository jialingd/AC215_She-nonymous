"""Text embedding backends shared by topic_model, rag and api.

* ``fastembed`` (default): ONNX sentence-transformer models, CPU-only, no PyTorch. The model name decides where
  the ONNX model comes from:
    - a fastembed hub model (e.g. ``sentence-transformers/all-MiniLM-L6-v2``): downloaded from Hugging Face on
      first use and cached in $FASTEMBED_CACHE_PATH (mounted volume / baked into the api image, so once);
    - a data path ``models/<...>`` (e.g. ``models/embedding/<sid>/onnx``, MS5): our own fine-tuned MiniLM,
      exported to ONNX by the embedding-tuner (embtune.main.export_onnx). Taken from $FASTEMBED_CACHE_PATH/<path>
      if it is there (the api image bakes it in), else from $DATA_ROOT/<path>, pulled from the bucket like any
      snapshot file. Run by fastembed as a custom model with the pooling the export recorded (mean + normalize,
      the same as the base model), so the base and the tuned model share the tokenizer / pooling code.
* ``tfidf``: offline fallback (TF-IDF + truncated SVD). Must be fitted on the corpus,
  then saved so queries are embedded in the same space.

Imports are lazy so containers only need the libraries for the backend they use.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

LOCAL_PREFIX = "models/"            # model names under this data-store prefix are our own ONNX exports
EXPORT_META = "onnx_export.json"    # written by embtune.main.export_onnx next to model.onnx


def is_local_model(model_name: str) -> bool:
    """True for a fine-tuned model exported into the data store (``models/embedding/<sid>/onnx``), False for a
    fastembed hub model (``org/name``)."""
    return model_name.startswith(LOCAL_PREFIX)


def model_cache() -> Path:
    return Path(os.environ.get("FASTEMBED_CACHE_PATH", "/app/data/.model_cache"))


def local_model_dir(model_name: str) -> Path:
    """Folder of an exported model: the copy baked into the image or already cached ($FASTEMBED_CACHE_PATH/<name>),
    else $DATA_ROOT/<name>, pulled from the bucket (no-op without DATA_BUCKET or when the files are current)."""
    baked = model_cache() / model_name
    if (baked / "model.onnx").is_file():
        return baked
    # imported here: rp_common.remote pulls in google-cloud-storage, which only this path needs
    from rp_common import remote, versioning

    remote.pull(model_name, root=versioning.DATA_ROOT)
    local = versioning.DATA_ROOT / model_name
    if not (local / "model.onnx").is_file():
        raise FileNotFoundError(
            f"embedding model {model_name!r} not found in {baked} or {local} (nor in the bucket). Export it with "
            "`python -m embtune.main --export-onnx --snapshot-id <sid>` (src/embedding-tuner) or set DATA_BUCKET.")
    return local


def local_model_tag(model_name: str) -> str:
    """Short version tag of an exported model, for collection names: models/embedding/<sid>/onnx -> ft-<sid>."""
    parts = model_name.rstrip("/").split("/")
    return f"ft-{parts[-2]}" if len(parts) >= 3 else model_name


def load_export_meta(model_dir: Path) -> dict:
    """Pooling / normalisation / dimension recorded by the export (defaults = sentence-transformers MiniLM)."""
    p = model_dir / EXPORT_META
    meta = json.loads(p.read_text()) if p.is_file() else {}
    if "dim" not in meta:
        meta["dim"] = int(json.loads((model_dir / "config.json").read_text())["hidden_size"])
    return {"pooling": "mean", "normalize": True, **meta}


def _register_custom(model_name: str, model_dir: Path, meta: dict) -> None:
    """Tell fastembed how to post-process our ONNX output (its registry is per process: register once)."""
    from fastembed import TextEmbedding
    from fastembed.common.model_description import ModelSource, PoolingType

    if any(m["model"].lower() == model_name.lower() for m in TextEmbedding.list_supported_models()):
        return
    pooling = {"mean": PoolingType.MEAN, "cls": PoolingType.CLS}[meta["pooling"]]
    # the source is never used: the model is always opened from a local folder (specific_model_path)
    TextEmbedding.add_custom_model(model=model_name, pooling=pooling, normalization=bool(meta["normalize"]),
                                   sources=ModelSource(url=f"file://{model_dir}"), dim=int(meta["dim"]),
                                   model_file="model.onnx", description="ResearchPulse fine-tuned MiniLM (ONNX)")


class Embedder:
    def __init__(self, backend: str = "fastembed", model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 model_dir: Path | None = None):
        # model_dir: open a local export from this folder instead of resolving model_name (the embedding-tuner's
        # parity check opens the folder it just wrote, never a cached or bucket copy).
        # The env var overrides the config so `just local` can switch to tfidf without editing pipeline.yaml.
        # Why fastembed/ONNX rather than PyTorch sentence-transformers: same MiniLM model, but CPU-only and without
        # the PyTorch dependency, so the images stay smaller and run on the CPU VM.
        self.backend = os.environ.get("EMBEDDING_BACKEND", backend)
        self.model_name = model_name
        self.model_dir: Path | None = Path(model_dir) if model_dir else None  # local (fine-tuned) model folder
        self._model = None

    # ---------------------------------------------------------------- fastembed
    def _fastembed(self):
        if self._model is None:
            from fastembed import TextEmbedding

            # all logical CPUs (onnxruntime defaults to physical cores only, i.e. half of a GCP e2 VM's vCPUs)
            threads = int(os.environ.get("EMBED_THREADS") or os.cpu_count() or 1)
            if is_local_model(self.model_name):
                self.model_dir = self.model_dir or local_model_dir(self.model_name)
                _register_custom(self.model_name, self.model_dir, load_export_meta(self.model_dir))
                # cache_dir = the model folder itself: fastembed only creates it (nothing is downloaded or written
                # for a local model), and it always exists, also outside the containers (tests, the tuner)
                self._model = TextEmbedding(self.model_name, cache_dir=str(self.model_dir), threads=threads,
                                            specific_model_path=str(self.model_dir))
            else:
                self._model = TextEmbedding(self.model_name, cache_dir=str(model_cache()), threads=threads)
        return self._model

    # ---------------------------------------------------------------- tfidf
    def fit(self, texts: list[str], dims: int = 128) -> "Embedder":
        if self.backend != "tfidf":
            return self
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import Normalizer

        # Fallback space: min_df=2 drops one-off tokens; SVD gives dense vectors; Normalizer makes them unit length
        # so cosine similarity is a dot product. random_state fixes the SVD so a refit is reproducible.
        # n_components is capped below the vocabulary size because TruncatedSVD needs n_components < n_features.
        vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        n_features = len(vec.fit(texts).vocabulary_)
        self._model = make_pipeline(
            vec,
            TruncatedSVD(n_components=max(2, min(dims, n_features - 1)), random_state=42),
            Normalizer(),
        ).fit(texts)
        return self

    def save(self, path: Path) -> None:
        if self.backend == "tfidf":
            import joblib

            # Must be saved: queries (e.g. in the api) have to be embedded with the same fitted vocabulary and SVD.
            joblib.dump(self._model, path)

    def load(self, path: Path) -> "Embedder":
        if self.backend == "tfidf":
            import joblib

            self._model = joblib.load(path)
        return self

    # ---------------------------------------------------------------- common
    @property
    def name(self) -> str:
        return self.model_name if self.backend == "fastembed" else "tfidf-svd"

    @property
    def tag(self) -> str:
        """Short model id for collection names: the hub name, ft-<sid> for a fine-tuned export, or tfidf-svd."""
        if self.backend == "fastembed" and is_local_model(self.model_name):
            return local_model_tag(self.model_name)
        return self.name

    def model_sha256(self) -> str | None:
        """sha256 of the local model.onnx (None for hub models / tfidf): recorded by rag, checked by the api."""
        if self.backend != "fastembed" or not is_local_model(self.model_name):
            return None
        from rp_common.versioning import file_sha256

        self.model_dir = self.model_dir or local_model_dir(self.model_name)
        return file_sha256(self.model_dir / "model.onnx")

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.backend == "fastembed":
            # float32 halves memory versus float64 for large embedding matrices (all warehouse posts in topic_model).
            return np.asarray(list(self._fastembed().embed(texts, batch_size=batch_size)), dtype=np.float32)
        if self.backend == "tfidf":
            if self._model is None:
                raise RuntimeError("tfidf embedder must be fit() or load()ed first")
            return np.asarray(self._model.transform(texts), dtype=np.float32)
        raise ValueError(f"unknown embedding backend {self.backend!r}")
