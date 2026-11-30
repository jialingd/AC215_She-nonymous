"""Unit tests for the embedding-tuner stage. No model download, no bucket: the pair construction, the split, the
metrics and the loss are tested on in-memory inputs; the training loop is tested with a tiny stand-in encoder."""
import numpy as np
import pandas as pd
import pytest

from embtune import main as embtune


def papers(n=12, years=(2023, 2024, 2025)):
    rows = []
    for i in range(n):
        rows.append({"paper_id": f"p{i}", "title": f"Method {i} for scalable learning of thing {i}",
                     "abstract": " ".join(f"word{i}_{j}" for j in range(40)), "year": years[i % len(years)]})
    return pd.DataFrame(rows)


def test_keywordize_drops_stop_words_and_keeps_order():
    assert embtune.keywordize("Diffusion Models Beat GANs on Image Synthesis") == "diffusion models beat gans image synthesis"
    assert embtune.keywordize("A Study of the Thing", n=2) == "study thing"


def test_make_pairs_filters_short_and_duplicate_titles():
    df = papers(6)
    df.loc[0, "abstract"] = "too short"                 # dropped: < min words
    df.loc[1, "title"] = df.loc[2, "title"]             # dropped: duplicate title (would be a false negative)
    pairs = embtune.make_pairs(df, min_abstract_words=30)
    assert len(pairs) == 4 and pairs["title"].is_unique


def test_split_by_year_is_time_ordered_with_random_fallback():
    pairs = embtune.make_pairs(papers(12), 30)
    train, held = embtune.split_by_year(pairs, train_until_year=2024, seed=0)
    assert train["year"].max() <= 2024 and held["year"].min() > 2024 and len(train) + len(held) == 12
    # all papers from one year: no time split possible -> seeded 80/20
    train2, held2 = embtune.split_by_year(embtune.make_pairs(papers(10, years=(2024,)), 30), 2024, seed=0)
    assert len(train2) == 8 and len(held2) == 2


def test_training_examples_mix_titles_and_keywords():
    pairs = embtune.make_pairs(papers(12), 30)
    ex = embtune.training_examples(pairs, keyword_frac=1.0, keyword_count=3, seed=0)
    assert all(len(q.split()) <= 3 for q, _ in ex)
    ex = embtune.training_examples(pairs, keyword_frac=0.0, keyword_count=3, seed=0)
    assert [q for q, _ in ex] == pairs["title"].tolist()


def test_retrieval_metrics_perfect_and_worst_case():
    d = np.eye(4, dtype=np.float32)
    assert embtune.retrieval_metrics(d, d, [1, 5]) == {"recall@1": 1.0, "recall@5": 1.0, "mrr": 1.0, "n": 4}
    q = np.roll(d, 1, axis=0)                           # every query matches someone else's document first
    m = embtune.retrieval_metrics(q, d, [1, 2])
    assert m["recall@1"] == 0.0 and m["recall@2"] == 1.0 and m["mrr"] == 0.5


def test_apply_env_overrides_are_typed(monkeypatch):
    monkeypatch.setenv("EMBTUNE_EPOCHS", "3")
    monkeypatch.setenv("EMBTUNE_LR", "1e-4")
    monkeypatch.setenv("EMBTUNE_EVAL_K", "1,3")
    cfg = embtune.apply_env_overrides(dict(embtune.DEFAULTS))
    assert cfg["epochs"] == 3 and cfg["lr"] == 1e-4 and cfg["eval_k"] == [1, 3]


def test_info_nce_loss_prefers_matching_pairs():
    torch = pytest.importorskip("torch")
    d = torch.eye(4)
    matched = embtune.info_nce_loss(d, d, scale=20.0)
    shuffled = embtune.info_nce_loss(torch.roll(d, 1, 0), d, scale=20.0)
    assert float(matched) < 0.01 < float(shuffled)


class _TinyEncoder:
    """Stand-in for SentenceTransformer: a bag-of-characters embedding with one trainable linear layer, so the
    training loop can run end to end in milliseconds."""

    def __init__(self):
        import torch

        torch.manual_seed(0)
        self.lin = torch.nn.Linear(26, 8)
        self.device = torch.device("cpu")

    def tokenize(self, texts):
        import torch

        x = torch.zeros(len(texts), 26)
        for i, t in enumerate(texts):
            for ch in t.lower():
                if "a" <= ch <= "z":
                    x[i, ord(ch) - 97] += 1
        return {"x": x}

    def __call__(self, features):
        return {"sentence_embedding": self.lin(features["x"])}

    def parameters(self):
        return self.lin.parameters()

    def train(self):
        pass

    def eval(self):
        pass


class _NoTracker:
    def log(self, data):
        pass


def test_train_loop_runs_and_lowers_the_loss():
    pytest.importorskip("torch")
    ex = [(f"query {chr(97 + i) * 3}", f"document {chr(97 + i) * 5} text") for i in range(16)]
    cfg = {**embtune.DEFAULTS, "epochs": 3, "batch_size": 8, "lr": 5e-2, "warmup_ratio": 0.0}
    enc = _TinyEncoder()
    first = float(embtune.info_nce_loss(enc(enc.tokenize([q for q, _ in ex])) ["sentence_embedding"],
                                        enc(enc.tokenize([d for _, d in ex]))["sentence_embedding"], 20.0))
    fit = embtune.train(enc, ex, cfg, _NoTracker())
    assert fit["steps"] == 6 and fit["last_epoch_loss"] < first


# --------------------------------------------------------------------------- ONNX export (MS5)
# A tiny BERT (1 layer, 16 dims, 20-word vocabulary) saved as a sentence-transformers model, built offline in the
# test: the export, the parity check and the --export-onnx command run on it exactly as on minilm-ft (no download).
WORDS = "diffusion models text generation graph neural networks language agents reasoning tool use the of a".split()


def tiny_st_model(path, seed=0, max_len=16):
    """Write a sentence-transformers folder (transformer + mean pooling + normalize) to `path`."""
    import torch
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer.modules import Normalize, Pooling, Transformer
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    hf_dir = path.parent / f"{path.name}-hf"
    vocab = {t: i for i, t in enumerate(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS])}
    tok = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]",
                                                       special_tokens=[("[CLS]", 2), ("[SEP]", 3)])
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", cls_token="[CLS]",
                            sep_token="[SEP]", mask_token="[MASK]", model_max_length=max_len).save_pretrained(hf_dir)
    torch.manual_seed(seed)
    BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=64)).save_pretrained(hf_dir)
    t = Transformer(str(hf_dir))
    SentenceTransformer(modules=[t, Pooling(16, "mean"), Normalize()], device="cpu").save(str(path))
    return path


TEXTS = ["diffusion models", "graph neural networks for language agents",
         " ".join(WORDS * 3)]  # 60 words: longer than the 16-token limit, so truncation must agree too


def test_st_postprocessing_reads_pooling_and_normalize(tmp_path):
    import json

    def write(modules, pool_cfg):
        (tmp_path / "1_Pooling").mkdir(exist_ok=True)
        (tmp_path / "modules.json").write_text(json.dumps(modules))
        (tmp_path / "1_Pooling" / "config.json").write_text(json.dumps(pool_cfg))

    tr = {"path": "", "type": "sentence_transformers.base.modules.transformer.Transformer"}
    pool = {"path": "1_Pooling", "type": "sentence_transformers.sentence_transformer.modules.pooling.Pooling"}
    norm = {"path": "2_Normalize", "type": "sentence_transformers.base.modules.normalize.Normalize"}
    write([tr, pool, norm], {"pooling_mode": "mean"})                       # sentence-transformers >= 6
    assert embtune._st_postprocessing(tmp_path) == ("mean", True)
    write([tr, pool], {"pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False})  # older format
    assert embtune._st_postprocessing(tmp_path) == ("cls", False)
    write([tr, pool], {"pooling_mode": "max"})                              # no fastembed equivalent
    with pytest.raises(ValueError, match="max"):
        embtune._st_postprocessing(tmp_path)


@pytest.mark.integration
def test_onnx_export_matches_pytorch_through_the_serving_code(tmp_path):
    """export_and_check(): the ONNX model, run by rp_common's Embedder (fastembed), gives the PyTorch embeddings."""
    pytest.importorskip("onnx")
    import json

    from rp_common.embeddings import Embedder

    sid = "20260101T000000Z-aaaaaa"
    out_dir = tmp_path / "models" / "embedding" / sid
    tiny_st_model(out_dir / embtune.MODEL_DIR)
    meta, rows = embtune.export_and_check(out_dir, sid)
    onnx_dir = out_dir / embtune.ONNX_DIR
    assert {"model.onnx", "tokenizer.json", "tokenizer_config.json", "config.json", "onnx_export.json"} <= {
        p.name for p in onnx_dir.iterdir()}
    assert meta["pooling"] == "mean" and meta["normalize"] and meta["dim"] == 16 and meta["max_length"] == 16
    assert meta["model_name"] == f"models/embedding/{sid}/onnx"
    assert meta["parity"]["min_cosine"] >= embtune.MIN_PARITY_COSINE and meta["parity"]["max_abs_diff"] < 1e-4
    assert json.loads((onnx_dir / "onnx_export.json").read_text())["parity"] == meta["parity"]
    assert {r["name"] for r in rows} >= {"onnx/model.onnx", "onnx/onnx_export.json"}

    # same numbers on texts the check did not use, including one cut at the 16-token limit
    from sentence_transformers import SentenceTransformer

    ref = SentenceTransformer(str(out_dir / embtune.MODEL_DIR), device="cpu").encode(TEXTS)
    got = Embedder("fastembed", meta["model_name"], model_dir=onnx_dir).embed(TEXTS)
    assert got.shape == (3, 16) and np.allclose(np.linalg.norm(got, axis=1), 1, atol=1e-5)
    assert np.allclose(got, ref, atol=1e-5)


@pytest.mark.integration
def test_onnx_export_max_length_and_mismatch_detection(tmp_path):
    pytest.importorskip("onnx")
    import json

    model_dir = tiny_st_model(tmp_path / "a")
    meta = embtune.export_onnx(model_dir, tmp_path / "onnx", max_length=8)  # shorter truncation than trained
    assert meta["max_length"] == 8
    assert json.loads((tmp_path / "onnx" / "tokenizer_config.json").read_text())["model_max_length"] == 8
    # the reference is truncated the same way, so the long text still matches
    p = embtune.check_onnx(model_dir, tmp_path / "onnx", "models/embedding/t8/onnx", texts=TEXTS, max_length=8)
    assert p["min_cosine"] >= embtune.MIN_PARITY_COSINE
    # an export of other weights must fail the check
    other = tiny_st_model(tmp_path / "b", seed=1)
    with pytest.raises(RuntimeError, match="differs"):
        embtune.check_onnx(other, tmp_path / "onnx", "models/embedding/t8b/onnx", texts=TEXTS, max_length=8)
    with pytest.raises(ValueError, match="positions"):
        embtune.export_onnx(model_dir, tmp_path / "onnx2", max_length=1000)


@pytest.mark.system
def test_export_onnx_command_updates_an_existing_run(tmp_path):
    """`python -m embtune.main --export-onnx` on a tuning run that is only in the bucket (file:// stand-in): the
    onnx/ folder and the updated manifest end up in the bucket, LATEST is untouched, nothing is retrained."""
    pytest.importorskip("onnx")
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    sid = "20260101T000000Z-bbbbbb"
    bucket = tmp_path / "bucket"
    run_dir = bucket / "models" / "embedding" / sid
    tiny_st_model(run_dir / "minilm-ft")
    (run_dir / "manifest.json").write_text(json.dumps({"snapshot_id": sid, "stage": "models/embedding",
                                                       "files": [{"name": "metrics.json"}], "metrics": {"after": {}}}))
    (bucket / "models" / "embedding" / "LATEST").write_text(sid + "\n")
    env = {**os.environ, "DATA_ROOT": str(tmp_path / "data"), "DATA_BUCKET": f"file://{bucket}",
           "LOG_DIR": str(tmp_path / "logs")}
    env.pop("SNAPSHOT_ID", None)
    r = subprocess.run([sys.executable, "-m", "embtune.main", "--export-onnx"], env=env, capture_output=True,
                       text=True, cwd=Path(embtune.__file__).resolve().parents[1], timeout=600)
    assert r.returncode == 0, r.stderr[-2000:]
    assert (run_dir / "onnx" / "model.onnx").is_file() and (run_dir / "onnx" / "onnx_export.json").is_file()
    m = json.loads((run_dir / "manifest.json").read_text())
    assert m["metrics"]["onnx"]["parity"]["min_cosine"] >= embtune.MIN_PARITY_COSINE and "after" in m["metrics"]
    assert "onnx/model.onnx" in {f["name"] for f in m["files"]} and "metrics.json" in {f["name"] for f in m["files"]}
    assert (bucket / "models" / "embedding" / "LATEST").read_text().strip() == sid
