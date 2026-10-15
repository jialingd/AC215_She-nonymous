"""Meta Kaggle (https://www.kaggle.com/datasets/kaggle/meta-kaggle): Kaggle's own public activity
tables (Datasets, Competitions, Kernels, ForumTopics, ForumMessages, ...). COLLECTOR TODO.

Suggested implementation: `kaggle datasets download kaggle/meta-kaggle -f <Table>.csv` with the
Kaggle API (needs KAGGLE_USERNAME / KAGGLE_KEY in .env, never in git), read only the tables in
`cfg["tables"]` with pandas, keep rows created in the last `cfg["days_back"]` days, and keep
AI/ML-related rows (titles/tags matching `cfg["keywords"]`). The full dump is several GB: download
individual CSV files, not the whole dataset, and cache them under data/raw_cache/ (git-ignored).

Record (one per dataset / competition / notebook / forum topic) - preprocessing.normalize_kaggle():
    id            str   "<kind>:<Kaggle Id>", e.g. "dataset:123456"
    kind          str   "dataset" | "competition" | "kernel" | "forum_topic"
    title         str
    text          str   subtitle / description / first forum message ("" if none)
    author        str   user name or id (hashed in preprocessing)
    created_at    str   ISO 8601
    votes         int   total votes
    comments      int   number of comments / forum messages
    tags          list[str]
    url           str   https://www.kaggle.com/...
    synthetic     bool  False
"""

from __future__ import annotations

from typing import Iterable


def collect(cfg: dict) -> Iterable[dict]:
    raise NotImplementedError("Meta Kaggle collector not written yet (see module docstring for the record format)")
