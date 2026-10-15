"""Source registry. Each module exposes `collect(cfg: dict) -> Iterable[dict]`.

`cfg` is that source's block in configs/pipeline.yaml (`ingestion.<name>`). Every yielded record
must have a unique string `"id"` and `"synthetic": False`; the other fields are listed in each
module's docstring (the contract preprocessing relies on). Records are written unchanged to
data/raw/<snapshot_id>/<name>.jsonl.

To add a source: create a module here, add it to SOURCES, add a block to configs/pipeline.yaml,
and a `normalize_<name>()` in services/preprocessing/src/preprocessing/sources.py.
"""

from ingestion.sources import arxiv, google_trends, hackernews, huggingface, kaggle_meta

# key = output file name (raw/<sid>/<key>.jsonl) = config block name
SOURCES = {
    "hackernews": hackernews,
    "arxiv": arxiv,
    "kaggle": kaggle_meta,
    "huggingface": huggingface,
    "google_trends": google_trends,
}
