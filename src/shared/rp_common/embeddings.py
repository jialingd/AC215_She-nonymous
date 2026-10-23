"""Text embedding backends shared by topic_model, rag and api.

* ``fastembed`` (default): ONNX sentence-transformer models (e.g. all-MiniLM-L6-v2),
  CPU-only, no PyTorch. Downloads the model from Hugging Face on first use and caches
  it in $FASTEMBED_CACHE_PATH (mounted volume so it is downloaded once).
* ``tfidf``: offline fallback (TF-IDF + truncated SVD). Must be fitted on the corpus,
  then saved so queries are embedded in the same space.

Imports are lazy so containers only need the libraries for the backend they use.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np


class Embedder:
    def __init__(self, backend: str = "fastembed", model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        # The env var overrides the config so `just local` can switch to tfidf without editing pipeline.yaml.
        # Why fastembed/ONNX rather than PyTorch sentence-transformers: same MiniLM model, but CPU-only and without
        # the PyTorch dependency, so the images stay smaller and run on the CPU VM.
        self.backend = os.environ.get("EMBEDDING_BACKEND", backend)
        self.model_name = model_name
        self._model = None

    # ---------------------------------------------------------------- fastembed
    def _fastembed(self):
        if self._model is None:
            from fastembed import TextEmbedding

            cache = os.environ.get("FASTEMBED_CACHE_PATH", "/app/data/.model_cache")
            # all logical CPUs (onnxruntime defaults to physical cores only, i.e. half of a GCP e2 VM's vCPUs)
            threads = int(os.environ.get("EMBED_THREADS") or os.cpu_count() or 1)
            self._model = TextEmbedding(self.model_name, cache_dir=cache, threads=threads)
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

    def embed(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        if self.backend == "fastembed":
            # float32 halves memory versus float64 for large embedding matrices (all warehouse posts in topic_model).
            return np.asarray(list(self._fastembed().embed(texts, batch_size=batch_size)), dtype=np.float32)
        if self.backend == "tfidf":
            if self._model is None:
                raise RuntimeError("tfidf embedder must be fit() or load()ed first")
            return np.asarray(self._model.transform(texts), dtype=np.float32)
        raise ValueError(f"unknown embedding backend {self.backend!r}")
