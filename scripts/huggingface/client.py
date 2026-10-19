"""Minimal dependency-free HTTP client for the Hugging Face Hub public REST API.

Every endpoint called from this folder is public and unauthenticated. Set HF_TOKEN
(or HUGGINGFACE_TOKEN) in the environment only to raise your rate limit -- never to
reach anything private.

List endpoints (/api/models, /api/datasets, /api/spaces) paginate with an RFC 8288
`Link: <...>; rel="next"` header -- `get_page` returns that next URL so callers can
keep walking until they reach the end of their time window.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

USER_AGENT = "researchpulse/0.1 (AC215 course project; huggingFace ingestion)"
BASE_URL = "https://huggingface.co"
_NEXT_RE = re.compile(r'<([^>]+)>\s*;\s*rel="?next"?')


class HfApiError(RuntimeError):
    pass


def _headers() -> dict[str, str]:
    h = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_TOKEN")
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def build_url(path: str, params: dict[str, Any] | None = None) -> str:
    query = f"?{urllib.parse.urlencode(params, doseq=True)}" if params else ""
    return f"{BASE_URL}{path}{query}"


def get_page(url: str, retries: int = 3, timeout: int = 30) -> tuple[Any, str | None]:
    """GET an absolute URL -> (parsed JSON, next-page URL or None).
    Retries on 429 / 5xx / transient network errors."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers=_headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                m = _NEXT_RE.search(resp.headers.get("Link", "") or "")
                return json.loads(resp.read()), (m.group(1) if m else None)
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(int(e.headers.get("Retry-After", 2 * (attempt + 1))))
                last_err = e
                continue
            if 500 <= e.code < 600:
                time.sleep(2 * (attempt + 1))
                last_err = e
                continue
            raise HfApiError(f"GET {url} -> HTTP {e.code}: {e.read()[:500]!r}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise HfApiError(f"GET {url} failed after {retries} attempts: {last_err}")


def get_json(path: str, params: dict[str, Any] | None = None, retries: int = 3, timeout: int = 30) -> Any:
    """Single-page GET {BASE_URL}{path}?params."""
    data, _ = get_page(build_url(path, params), retries=retries, timeout=timeout)
    return data
