"""arXiv: newly submitted AI/ML papers. COLLECTOR TODO (interface ready).

Suggested implementation: the arXiv API (http://export.arxiv.org/api/query, Atom feed, no key;
max ~1 request / 3 s) or the `arxiv` Python package, querying `cfg["categories"]` for the last
`cfg["days_back"]` days, up to `cfg["max_results"]` papers.

Record (one per paper) - preprocessing.normalize_arxiv() expects exactly these fields:
    id                str        arXiv id without version, e.g. "2510.01234"
    title             str
    abstract          str
    authors           list[str]
    categories        list[str]  e.g. ["cs.LG", "cs.CL"]
    primary_category  str        e.g. "cs.LG"
    published         str        ISO 8601, e.g. "2026-10-10T17:59:01Z" (first version)
    updated           str        ISO 8601 (latest version)
    url               str        https://arxiv.org/abs/<id>
    pdf_url           str
    synthetic         bool       False

arXiv papers are used twice: as a trend signal (papers per topic per day) and, via the warehouse,
as part of the RAG knowledge base (see src/rag-indexer).
"""

from __future__ import annotations

from typing import Iterable


def collect(cfg: dict) -> Iterable[dict]:
    raise NotImplementedError("arXiv collector not written yet (see module docstring for the record format)")
