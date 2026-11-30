"""Global sequence model: ONE LSTM shared by all topics. This is the primary model that ranks trends.json.

Why global: each topic alone is a short, sparse daily series (often 0-3 posts a day), far too little to
train a sequence model on. Pooling every topic's windows into one training set lets the model learn
"what the last few weeks look like before a topic takes off" from all topics at once.

    topic x day table (trends/topic_daily.parquet)
        -> per-day features: log volume, log engagement, log unique authors, share of the day's posts,
           log count per platform (hn, arxiv, hf)
        -> sliding windows of the last `lookback` days ending at as-of date t   [topics, lookback, features]
        -> LSTM (hidden `hidden`) -> last hidden state -> logistic output = P(topic grows in the next 7 days)

Same label, time split and metric as the baseline scorers in main.py (precision@K on later as-of dates), so the
LSTM is directly comparable with popularity / growth / z-score / rule_score / logreg. Training dates also
stop `short_window` days before the split so no training label looks into the test period (embargo).

Engagement that is not final yet (the last `eng_mask_days` days, see main.py "ENGAGEMENT IS READ ONLY ONCE IT IS
FINAL") is zeroed in every window: always the same positions, in training and scoring alike.

Implemented with JAX + optax (CPU wheels from PyPI) instead of PyTorch to keep the image small.
Hyperparameters are fixed defaults from configs/pipeline.yaml (trends.sequence_model); they are not tuned yet.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

PLATFORMS = ("hn", "arxiv", "hf")
ENGAGEMENT = 1  # index of log engagement in the feature axis of topic_tensor()


# --------------------------------------------------------------------------- data (numpy, unit-tested)
def topic_tensor(daily: pd.DataFrame, platforms: tuple[str, ...] = PLATFORMS
                 ) -> tuple[np.ndarray, pd.DatetimeIndex, np.ndarray, np.ndarray]:
    """daily (topic x day, full calendar grid) -> topic ids, days, features [T, D, F], volume [T, D]."""
    topics = np.array(sorted(daily["topic_id"].unique()))
    days = pd.DatetimeIndex(sorted(daily["day"].unique()))
    grid = daily.set_index(["topic_id", "day"]).reindex(
        pd.MultiIndex.from_product([topics, days], names=["topic_id", "day"]), fill_value=0)

    def mat(col: str) -> np.ndarray:
        if col not in grid:
            return np.zeros((len(topics), len(days)), dtype=np.float32)
        return grid[col].to_numpy(dtype=np.float32).reshape(len(topics), len(days))

    volume = mat("posts")
    share = volume / np.maximum(volume.sum(axis=0, keepdims=True), 1.0)
    # F = 7 features per (topic, day): log volume, log engagement, log unique authors, share, log hn / arxiv / hf.
    # log1p compresses heavy-tailed counts; "hf" is the attention-only signal (not part of volume / label).
    feats = [np.log1p(volume), np.log1p(np.maximum(mat("engagement"), 0)), np.log1p(mat("unique_authors")), share]
    feats += [np.log1p(mat(p)) for p in platforms]  # platforms without "hf" = ablation (use_hf: false)
    return topics, days, np.stack(feats, axis=-1).astype(np.float32), volume


def future_labels(volume: np.ndarray, sw: int, ratio: float, min_posts: int) -> np.ndarray:
    """Label per (topic, day i): volume in days (i, i+sw] >= ratio * volume in (i-sw, i] and >= min_posts.

    Identical to main.future_label; NaN where the future window is not fully observed.
    """
    T, D = volume.shape
    c = np.concatenate([np.zeros((T, 1), np.float32), np.cumsum(volume, axis=1)], axis=1)  # c[:, k] = sum[0:k]
    # the last sw days stay NaN (future window not observed) and are dropped by SequenceScorer._xy()
    y = np.full((T, D), np.nan, dtype=np.float32)
    for i in range(D - sw):
        cur = c[:, i + 1] - c[:, max(0, i + 1 - sw)]
        nxt = c[:, i + 1 + sw] - c[:, i + 1]
        y[:, i] = ((nxt >= ratio * np.maximum(cur, 1)) & (nxt >= min_posts)).astype(np.float32)
    return y


def windows(X: np.ndarray, day_idx: list[int], lookback: int, eng_mask_days: int = 0) -> np.ndarray:
    """Windows of the last `lookback` days ending at each day index (zero-padded before the first day).

    Returns [len(day_idx) * T, lookback, F], ordered day-major (all topics of day_idx[0], then day_idx[1], ...).
    `eng_mask_days` > 0 zeroes the engagement feature of the last that many days of every window (not final yet).
    """
    T, D, F = X.shape
    # The window for day i covers days i-lookback+1 .. i (inclusive), i.e. only data up to the as-of date.
    # Shape per as-of date: [T topics, lookback=28, F=7]; stacked over dates -> [dates * T, 28, 7].
    pad = np.concatenate([np.zeros((T, lookback - 1, F), X.dtype), X], axis=1)
    w = np.concatenate([pad[:, i:i + lookback, :] for i in day_idx], axis=0)
    if eng_mask_days > 0:
        w[:, max(0, lookback - eng_mask_days):, ENGAGEMENT] = 0.0
    return w


# --------------------------------------------------------------------------- model (JAX)
class LSTMClassifier:
    def __init__(self, hidden: int = 32, epochs: int = 20, batch_size: int = 256, lr: float = 1e-3, seed: int = 42):
        self.hidden, self.epochs, self.batch_size, self.lr, self.seed = hidden, epochs, batch_size, lr, seed
        self.params = None

    def _init(self, n_feat: int, key):
        import jax

        H = self.hidden
        k1, k2, k3 = jax.random.split(key, 3)
        # uniform(-1/sqrt(H), 1/sqrt(H)) init (the usual LSTM default); the 4H columns are the gates i, f, g, o
        s = 1.0 / np.sqrt(H)
        b = np.zeros(4 * H, np.float32)
        b[H:2 * H] = 1.0  # forget-gate bias 1: remember by default
        return {"wx": jax.random.uniform(k1, (n_feat, 4 * H), minval=-s, maxval=s),
                "wh": jax.random.uniform(k2, (H, 4 * H), minval=-s, maxval=s),
                "b": b, "wo": jax.random.uniform(k3, (H, 1), minval=-s, maxval=s), "bo": np.zeros(1, np.float32)}

    @staticmethod
    def _logits(p, x):
        import jax
        import jax.numpy as jnp

        H = p["wh"].shape[0]

        def cell(carry, xt):
            h, c = carry
            z = xt @ p["wx"] + h @ p["wh"] + p["b"]
            i, f, g, o = (jax.nn.sigmoid(z[:, :H]), jax.nn.sigmoid(z[:, H:2 * H]),
                          jnp.tanh(z[:, 2 * H:3 * H]), jax.nn.sigmoid(z[:, 3 * H:]))
            c = f * c + i * g
            h = o * jnp.tanh(c)
            return (h, c), None

        zeros = jnp.zeros((x.shape[0], H))
        # scan over time: x is [batch, lookback, F] -> [lookback, batch, F]; only the last hidden state is used
        (h, _), _ = jax.lax.scan(cell, (zeros, zeros), jnp.swapaxes(x, 0, 1))
        return (h @ p["wo"] + p["bo"])[:, 0]

    def fit(self, X: np.ndarray, y: np.ndarray,
            on_epoch: Callable[[int, float], None] | None = None) -> "LSTMClassifier":
        import jax
        import jax.numpy as jnp
        import optax

        # per-feature standardisation fitted on the TRAINING windows only and reused in predict_proba(), so test
        # statistics never leak into training (recomputed when the model is refit on all dates)
        self.mu = X.reshape(-1, X.shape[-1]).mean(0)
        self.sd = X.reshape(-1, X.shape[-1]).std(0) + 1e-6
        Xn = ((X - self.mu) / self.sd).astype(np.float32)
        pos = max(float(y.sum()), 1.0)
        pos_weight = (len(y) - pos) / pos  # class imbalance, like class_weight="balanced" in logreg
        params = self._init(X.shape[-1], jax.random.PRNGKey(self.seed))
        opt = optax.adam(self.lr)
        state = opt.init(params)

        def loss_fn(p, xb, yb):
            z = self._logits(p, xb)
            # weight 1 for negatives, pos_weight for positives -> both classes contribute equally to the loss
            return jnp.mean(optax.sigmoid_binary_cross_entropy(z, yb) * (1 + (pos_weight - 1) * yb))

        @jax.jit
        def step(p, s, xb, yb):
            loss, g = jax.value_and_grad(loss_fn)(p, xb, yb)
            upd, s = opt.update(g, s, p)
            return optax.apply_updates(p, upd), s, loss

        rng = np.random.default_rng(self.seed)
        n, bs = len(Xn), self.batch_size
        self.history = []
        for epoch in range(self.epochs):
            order = rng.permutation(n)
            losses = []
            # the last partial batch is dropped (a different one each epoch because of the shuffle); no validation set
            # or early stopping: epochs=20 is a fixed default (configs/pipeline.yaml -> trends.sequence_model)
            for k in range(0, n - n % bs if n >= bs else n, bs):  # fixed batch shape -> one jit compile
                idx = order[k:k + bs]
                params, state, loss = step(params, state, Xn[idx], y[idx].astype(np.float32))
                losses.append(float(loss))
            self.history.append(round(float(np.mean(losses)), 4))
            if on_epoch is not None:  # e.g. one W&B point per epoch (trends/main.py)
                on_epoch(epoch + 1, self.history[-1])
        self.params = params
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import jax

        Xn = ((X - self.mu) / self.sd).astype(np.float32)
        return np.asarray(jax.nn.sigmoid(self._logits(self.params, Xn)))

    # ---- persistence: weights + input standardisation in one .npz (no pickle), hyper-parameters as JSON.
    # main.py writes trends/<sid>/lstm.npz (pushed to the bucket, listed in the manifest, logged as a W&B artifact).
    def save(self, path: Path, **meta) -> Path:
        path = Path(path)
        arrays = {f"param_{k}": np.asarray(v) for k, v in self.params.items()}
        hp = {"hidden": self.hidden, "epochs": self.epochs, "batch_size": self.batch_size, "lr": self.lr,
              "seed": self.seed, "history": self.history, **meta}
        with open(path, "wb") as f:  # a file handle keeps the exact name (np.savez would append .npz)
            np.savez(f, mu=self.mu, sd=self.sd, hparams=np.array(json.dumps(hp)), **arrays)
        return path

    @classmethod
    def load(cls, path: Path) -> "LSTMClassifier":
        z = np.load(path, allow_pickle=False)
        hp = json.loads(str(z["hparams"]))
        m = cls(hidden=hp["hidden"], epochs=hp["epochs"], batch_size=hp["batch_size"], lr=hp["lr"], seed=hp["seed"])
        m.mu, m.sd, m.history = z["mu"], z["sd"], hp.get("history", [])
        m.params = {k[len("param_"):]: z[k] for k in z.files if k.startswith("param_")}
        return m


# --------------------------------------------------------------------------- glue used by main.py
class SequenceScorer:
    """Builds the windows from the topic x day table, trains the shared LSTM, scores any as-of date."""

    def __init__(self, daily: pd.DataFrame, cfg: dict, sw: int, ratio: float, min_posts: int,
                 eng_mask_days: int = 0):
        self.cfg, self.sw, self.eng_mask_days = cfg, sw, int(eng_mask_days)
        self.lookback = int(cfg.get("lookback", 28))
        # ablation switch (configs/pipeline.yaml trends.sequence_model.use_hf): false drops the "hf" input column
        self.platforms = PLATFORMS if cfg.get("use_hf", True) else tuple(p for p in PLATFORMS if p != "hf")
        self.topics, self.days, self.X, vol = topic_tensor(daily, self.platforms)
        self.y = future_labels(vol, sw, ratio, min_posts)
        self.day_pos = {d: i for i, d in enumerate(self.days)}
        self.model: LSTMClassifier | None = None

    def _xy(self, dates) -> tuple[np.ndarray, np.ndarray]:
        idx = [self.day_pos[d] for d in dates if d in self.day_pos]
        Xw = windows(self.X, idx, self.lookback, self.eng_mask_days)
        y = np.concatenate([self.y[:, i] for i in idx]) if idx else np.zeros(0)
        # drop (topic, date) pairs whose label is unknown (future window not fully observed)
        keep = ~np.isnan(y)
        return Xw[keep], y[keep]

    def fit(self, train_dates, on_epoch: Callable[[int, float], None] | None = None) -> dict:
        """Train on as-of dates; returns info (or a skip reason) for backtest.json."""
        X, y = self._xy(train_dates)
        min_n = int(self.cfg.get("min_train_sequences", 200))
        if len(y) < min_n or len(set(y.tolist())) < 2:
            self.model = None
            return {"skipped": f"need >= {min_n} training windows with both labels (have {len(y)})"}
        t0 = time.time()
        self.model = LSTMClassifier(hidden=int(self.cfg.get("hidden", 32)), epochs=int(self.cfg.get("epochs", 20)),
                                    batch_size=int(self.cfg.get("batch_size", 256)),
                                    lr=float(self.cfg.get("learning_rate", 1e-3)),
                                    seed=int(self.cfg.get("seed", 42))).fit(X, y, on_epoch=on_epoch)
        return {"train_windows": int(len(y)), "positive_rate": round(float(y.mean()), 4),
                "loss_by_epoch": self.model.history, "fit_seconds": round(time.time() - t0, 1),
                "lookback": self.lookback, "hidden": self.model.hidden, "epochs": self.model.epochs,
                "input_platforms": list(self.platforms), "engagement_mask_days": self.eng_mask_days}

    def scores(self, dates) -> pd.DataFrame:
        """DataFrame(topic_id, asof, lstm) for the given as-of dates."""
        dates = [d for d in dates if d in self.day_pos]
        if self.model is None or not dates:
            return pd.DataFrame(columns=["topic_id", "asof", "lstm"])
        # windows() is day-major, so tile(topics) / repeat(dates) below line up with the rows of p
        p = self.model.predict_proba(windows(self.X, [self.day_pos[d] for d in dates], self.lookback,
                                             self.eng_mask_days))
        return pd.DataFrame({"topic_id": np.tile(self.topics, len(dates)),
                             "asof": pd.DatetimeIndex(dates).repeat(len(self.topics)), "lstm": p})


def embargoed(train_dates, split, sw: int):
    """Training as-of dates whose label window (t, t+sw] ends before the test period starts."""
    return [d for d in train_dates if d + pd.Timedelta(days=sw) < split]
