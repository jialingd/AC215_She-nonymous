"""Hugging Face Hub: new / trending models, datasets and daily papers. COLLECTOR TODO.

Suggested implementation: `huggingface_hub.HfApi().list_models(sort="created_at", ...)`,
`list_datasets(...)` and the daily-papers endpoint (https://huggingface.co/api/daily_papers),
limited to the last `cfg["days_back"]` days and `cfg["limit"]` items per kind. HF_TOKEN in .env is
optional (higher rate limits); never commit it.

Record (one per model / dataset / paper) - preprocessing.normalize_huggingface():
    id            str   "<kind>:<repo id or arXiv id>", e.g. "model:org/name"
    kind          str   "model" | "dataset" | "paper"
    title         str   repo id or paper title
    text          str   short description / model-card summary / paper abstract
    author        str   organisation or user
    created_at    str   ISO 8601
    likes         int
    downloads     int   (0 for papers)
    tags          list[str]   e.g. pipeline tag, library, task
    url           str   https://huggingface.co/...
    synthetic     bool  False
"""

from __future__ import annotations

from typing import Iterable


def collect(cfg: dict) -> Iterable[dict]:
    raise NotImplementedError("Hugging Face collector not written yet (see module docstring for the record format)")
