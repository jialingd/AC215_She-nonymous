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
