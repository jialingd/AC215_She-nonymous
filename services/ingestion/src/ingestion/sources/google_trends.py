"""Google Trends: daily search interest for AI/ML keywords. COLLECTOR TODO.

Unlike the other sources this is a TIME SERIES, not documents: it does not go through the topic
model. Preprocessing writes it to processed/<sid>/google_trends.parquet so the trend stage can
use it as an external popularity signal for topics whose keywords match.

Suggested implementation: `pytrends` (unofficial, no key, rate-limited: batch 5 keywords per
request and sleep between requests) for `cfg["keywords"]` over `cfg["timeframe"]` and `cfg["geo"]`.

Record (one per keyword per day) - preprocessing.normalize_google_trends():
    id         str   "<keyword>|<date>"
    keyword    str
    date       str   "YYYY-MM-DD"
    interest   int   0-100 (Google's relative scale within one request)
    geo        str   "" = worldwide
    timeframe  str   e.g. "today 3-m"
    synthetic  bool  False
"""

from __future__ import annotations

from typing import Iterable


def collect(cfg: dict) -> Iterable[dict]:
    raise NotImplementedError("Google Trends collector not written yet (see module docstring for the record format)")
