"""Source registry. Each module exposes `collect(cfg: dict) -> Iterable[dict]`.

`cfg` is that source's block in configs/pipeline.yaml (`ingestion.<name>`). Every yielded record
must have a unique string `"id"`; the other fields are listed in each module's docstring (the
contract preprocessing relies on). Records are written unchanged to data/raw/<snapshot_id>/<name>.jsonl.

To add a source: create a module here, add it to SOURCES, add a block to configs/pipeline.yaml,
and a `normalize_<name>()` in src/data-processor/preprocessing/sources.py.
"""

from ingestion.sources import arxiv, hackernews, hf_articles, huggingface

# key = output file name (raw/<sid>/<key>.jsonl) = config block name
SOURCES = {
    "hackernews": hackernews,
    "arxiv": arxiv,
    "huggingface": huggingface,
    "hf_articles": hf_articles,
}
