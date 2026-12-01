# MS5: the rag index is built with the fine-tuned MiniLM (an ONNX export under models/embedding/<sid>/onnx in the
# bucket) instead of the base model. Tested here without a real model: the export folder holds a fake model.onnx and
# fastembed's TextEmbedding is replaced by a stand-in that embeds by hashed words; the real ONNX round trip (export
# -> fastembed -> same vectors as PyTorch) is tested in src/embedding-tuner/tests.
"""Fine-tuned encoder: model resolution (image / bucket), collection naming, and the rag stage end to end."""
import hashlib
import json

import numpy as np
import pytest
from rp_common import embeddings as rpe
from rp_common import versioning
from rp_common.embeddings import Embedder

from rag.main import collection_name

BASE = "sentence-transformers/all-MiniLM-L6-v2"
FT = "models/embedding/20261023T064636Z-158194/onnx"
FT2 = "models/embedding/20261201T000000Z-abcdef/onnx"


@pytest.fixture(autouse=True)
def no_env(monkeypatch, tmp_path):
    """No bucket, no backend override from a developer's .env; the model cache is an empty tmp folder."""
    for var in ("DATA_BUCKET", "EMBEDDING_BACKEND", "CHROMA_HOST", "SNAPSHOT_ID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FASTEMBED_CACHE_PATH", str(tmp_path / "model_cache"))
    monkeypatch.setattr(versioning, "DATA_ROOT", tmp_path / "data")


def write_export(folder, onnx=b"fake onnx", dim=8):
    """What embtune.export_onnx writes, with a stand-in model.onnx."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "model.onnx").write_bytes(onnx)
    (folder / "config.json").write_text(json.dumps({"hidden_size": dim}))
    (folder / "onnx_export.json").write_text(json.dumps({"pooling": "mean", "normalize": True, "dim": dim}))
    return folder


class FakeTextEmbedding:
    """Stand-in for fastembed.TextEmbedding: records how it was opened, embeds by hashed words (8-d, unit norm)."""
    registered: dict = {}
    opened: list = []

    def __init__(self, model_name, cache_dir=None, threads=None, specific_model_path=None):
        self.model_name = model_name
        FakeTextEmbedding.opened.append({"model": model_name, "path": specific_model_path, "cache_dir": cache_dir})

    @classmethod
    def list_supported_models(cls):
        return [{"model": m} for m in cls.registered]

    @classmethod
    def add_custom_model(cls, model, **kw):
        assert model not in cls.registered, "registered twice"
        cls.registered[model] = kw

    def embed(self, texts, batch_size=64):
        for t in texts:
            v = np.zeros(8, dtype=np.float32)
            for w in t.lower().split():
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 8] += 1
            yield v / max(np.linalg.norm(v), 1e-9)


@pytest.fixture
def fake_fastembed(monkeypatch):
    import fastembed

    FakeTextEmbedding.registered, FakeTextEmbedding.opened = {}, []
    monkeypatch.setattr(fastembed, "TextEmbedding", FakeTextEmbedding)
    return FakeTextEmbedding


# ---------------------------------------------------------------------------- collection name = model version
def test_collection_name_carries_the_model_version(monkeypatch):
    names = {m: collection_name("researchpulse_papers", Embedder("fastembed", m)) for m in (BASE, FT, FT2)}
    # the base model's name is the one every snapshot up to MS4 recorded (unchanged)
    assert names[BASE] == "researchpulse_papers_sentence-transformers_all-MiniLM-L6-v2"
    # a fine-tuned export: the tuning snapshot id is the version in the name, so a new model never reuses an index
    assert names[FT] == "researchpulse_papers_ft-20261023T064636Z-158194"
    assert names[FT2] == "researchpulse_papers_ft-20261201T000000Z-abcdef"
    assert len(set(names.values())) == 3 and all(len(n) <= 60 for n in names.values())
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")  # offline override: the name says tfidf, not the config model
    assert collection_name("researchpulse_papers", Embedder("fastembed", FT)) == "researchpulse_papers_tfidf-svd"


def test_model_name_decides_hub_or_local_export():
    assert rpe.is_local_model(FT) and not rpe.is_local_model(BASE)
    assert rpe.local_model_tag(FT) == "ft-20261023T064636Z-158194"
    assert Embedder("fastembed", BASE).model_sha256() is None  # hub model: nothing to pin


# ---------------------------------------------------------------------------- where the model comes from
def test_baked_copy_wins_over_data_root(tmp_path):
    baked = write_export(tmp_path / "model_cache" / FT, onnx=b"baked")
    write_export(tmp_path / "data" / FT, onnx=b"pulled")
    assert rpe.local_model_dir(FT) == baked
    assert Embedder("fastembed", FT).model_sha256() == hashlib.sha256(b"baked").hexdigest()


@pytest.mark.integration
def test_export_is_pulled_from_the_bucket(tmp_path, monkeypatch):
    write_export(tmp_path / "bucket" / FT, onnx=b"from the bucket")
    monkeypatch.setenv("DATA_BUCKET", f"file://{tmp_path / 'bucket'}")
    d = rpe.local_model_dir(FT)
    assert d == tmp_path / "data" / FT and (d / "model.onnx").read_bytes() == b"from the bucket"


def test_missing_export_says_how_to_make_it():
    with pytest.raises(FileNotFoundError, match="export-onnx"):
        rpe.local_model_dir(FT)


def test_local_export_runs_as_fastembed_custom_model(tmp_path, fake_fastembed):
    import fastembed.common.model_description as md

    baked = write_export(tmp_path / "model_cache" / FT)
    v = Embedder("fastembed", FT).embed(["diffusion models", "graph neural networks"])
    assert v.shape == (2, 8) and v.dtype == np.float32
    reg = fake_fastembed.registered[FT]
    assert reg["pooling"] == md.PoolingType.MEAN and reg["normalization"] is True and reg["dim"] == 8
    assert reg["model_file"] == "model.onnx"
    assert fake_fastembed.opened[-1] == {"model": FT, "path": str(baked), "cache_dir": str(baked)}
    Embedder("fastembed", FT).embed(["again"])  # a second embedder in the same process: registered once only
    assert len(fake_fastembed.opened) == 2


# ---------------------------------------------------------------------------- the rag stage end to end
@pytest.mark.integration
def test_rag_stage_builds_a_versioned_index_with_the_finetuned_model(tmp_path, monkeypatch, fake_fastembed):
    """rag.main with rag.embedding_model = an export: collection named after the model version, manifest records
    the model as used + its sha256, the exported chroma/ copy answers queries embedded with the same model."""
    import chromadb
    import yaml

    import rag.main as rag

    data = tmp_path / "data"
    write_export(tmp_path / "model_cache" / FT, onnx=b"tuned v1")
    kb = data / "kb" / "raw" / "icml"
    kb.mkdir(parents=True)
    papers = [{"paper_id": f"icml-{i}", "title": f"Paper {i} on {topic}", "year": 2025,
               "abstract": f"We study {topic} and propose a method for {topic} with strong results on benchmarks."}
              for i, topic in enumerate(["diffusion models", "graph neural networks", "reinforcement learning"])]
    (kb / "2025.jsonl").write_text("\n".join(json.dumps(p) for p in papers))
    cfg = {"rag": {"kb_dir": "kb/raw", "venues": ["ICML"], "embedding_backend": "fastembed", "embedding_model": FT,
                   "chunk_words": 200, "chunk_overlap": 40, "collection": "researchpulse_papers",
                   "example_queries": ["graph neural networks"], "top_k": 2}}
    (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("PIPELINE_CONFIG", str(tmp_path / "pipeline.yaml"))
    monkeypatch.setenv("SNAPSHOT_ID", "20261201T000000Z-rag001")
    monkeypatch.setattr(rag, "DATA_ROOT", data)

    rag.main()

    m = json.loads((data / "rag" / "20261201T000000Z-rag001" / "manifest.json").read_text())
    p = m["params"]
    assert p["collection_name"] == "researchpulse_papers_ft-20261023T064636Z-158194"
    assert (p["embedding_backend"], p["embedding_model"]) == ("fastembed", FT)
    assert p["embedding_model_sha256"] == hashlib.sha256(b"tuned v1").hexdigest()
    col = chromadb.PersistentClient(path=str(data / "rag" / "20261201T000000Z-rag001" / "chroma")).get_collection(
        p["collection_name"])
    assert col.count() == 3
    q = Embedder("fastembed", FT).embed(["graph neural networks"])[0]
    assert col.query(query_embeddings=[q.tolist()], n_results=1)["ids"][0] == ["icml-1#0"]
    # same knowledge base, another model version -> another fingerprint (the index is rebuilt, never reused)
    files = rag.kb_files(data / "kb" / "raw")
    assert rag.fingerprint(files, cfg["rag"], f"{FT}@{p['embedding_model_sha256'][:16]}") == m["metrics"]["kb_fingerprint"]
    assert rag.fingerprint(files, cfg["rag"], FT2) != m["metrics"]["kb_fingerprint"]


# RAG_EMBEDDING_MODEL overrides rag.embedding_model (`just demo` keeps the base MiniLM without the team bucket); an empty
# value falls back to the config, and the collection name follows the model actually used.
def test_embedding_model_env_override(monkeypatch):
    from rag.main import collection_name, embedding_model
    from rp_common.embeddings import Embedder

    cfg = {"embedding_model": "models/embedding/20261023T064636Z-158194/onnx"}
    monkeypatch.delenv("RAG_EMBEDDING_MODEL", raising=False)
    assert embedding_model(cfg) == cfg["embedding_model"]
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", " ")
    assert embedding_model(cfg) == cfg["embedding_model"]
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    base = embedding_model(cfg)
    assert base == "sentence-transformers/all-MiniLM-L6-v2"
    assert collection_name("researchpulse_papers", Embedder("fastembed", base)) != collection_name(
        "researchpulse_papers", Embedder("fastembed", cfg["embedding_model"]))
