"""Hacker News via the official Algolia search API (free, no key). IMPLEMENTED.

What is collected (configs/pipeline.yaml -> ingestion.hackernews)
------------------------------------------------------------------
STORIES ONLY, no comment text: popularity = `points`, `num_comments`, `points_pct`, `day_rank`.

1. POPULARITY TIERS, relative to the same UTC day (HN traffic changes over 3 years, so no fixed cut-off).
   Among all stories of the day with >= `min_points` (2; 1 point is only the submitter's own vote):
     high  points >= the day's `high_quantile` (0.95)  -> all kept          sample_weight 1
     mid   between `mid_quantile` (0.75) and high      -> all kept          sample_weight 1
     low   below the day's mid_quantile                -> random `low_sample_rate` (20 %) kept,
                                                          sample_weight = 1 / rate (5)
   The low-tier draw is a hash of the story id, so re-runs keep the same stories. Weighted counts estimate
   the true number of posts, and early low-traction signals of a new topic are not lost.
2. ANY LINK: blogs, news, GitHub, papers or Ask/Show HN text. `link_type` records what was linked
   (research / github / ai_org / social / text / web).
3. AI/ML ONLY. A story is kept if the first rule that applies says so (`ai_check`):
     domain          links to an AI research venue or AI lab (`ai_domains`: Hugging Face, OpenReview,
                     NeurIPS / ICML / ICLR / ACL / CVF / AAAI / JMLR, openai.com, anthropic.com, ...)
                     or to ANY *.ai site (`ai_tlds`, e.g. meta.ai, liquid.ai, krea.ai)
     arxiv_category  links to an arXiv paper whose category tag is AI/ML (`arxiv_categories`, e.g. cs.LG)
     keyword         title or link URL contains an AI/ML term as a whole word (`ai_terms`: AI, LLM, GPT,
                     diffusion, image model, coding agent, Llama, Claude, vLLM, ...)
     semantic        no keyword, but the title is close to AI/ML descriptions (`semantic_anchors`) in
                     MiniLM embedding space: cosine >= `semantic_threshold` (0.45), or >= the lower
                     `semantic_threshold_research` (0.35) when the story links to a general research site
                     (IEEE, ACM, Nature, Science, ...: many AI papers, but not only AI). The score is stored in
                     `ai_score` so thresholds can be tuned (scripts/eval_hn_filter.py).
   Everything else is dropped, e.g. arXiv / IEEE papers from other fields.

WHEN: a lagged window from the fixed `start_date` (2023-09-01, the same first day as arXiv and Hugging Face)
up to `window_end_days_ago` (7) days ago. Collected days are remembered in data/state/hackernews_days.json: the
first run backfills from start_date (queried in `chunk_days` blocks), every nightly run fetches the day that just
turned 7 days old, and days missing in between (e.g. 2023-09-01..2023-10-16, before the old rolling 1095-day
window started) are caught up by the next run. Without `start_date` the legacy rolling window
`window_start_days_ago` (today - N days) is used; it moves forward every day, so its first days were never
collected -> avoid it.

TWO PASSES (MS5, was a single pass at 30 days): which stories exist, and so every COUNT (volume, authors, share,
per-source counts), is final on the posting day; only the ENGAGEMENT (points, num_comments) keeps growing for a
while. So a day is collected at T-7 (counts, tiers, sample weights are fixed then) and its engagement is fetched
once more at T-`engagement_refresh_days_ago` (30) by refresh_engagement(): days collected while younger than that
are listed as `refresh_pending`, and once they are 30 days old the day's stories are queried again and their
current points / num_comments are written to hackernews_engagement.jsonl.

STATE: ONE file, data/state/hackernews_state.json = {"version": 2, "done": [days], "refresh_pending": [days]},
written atomically (temp file + rename) and uploaded as one object, so "collected" and "still to refresh" can
never disagree (a day marked done whose refresh entry was lost would never be refreshed). The legacy list file
hackernews_days.json (= done) is still written as a mirror for older images, and is read once to migrate when
hackernews_state.json does not exist yet. Upload order is legacy mirror first: if the run dies between the two
uploads, the authoritative file is the older one and the day is simply collected again (dedup on post_id).

FAILURES: a block whose request fails is skipped and stays undone / pending, the other blocks go on, and at the
end the generator RAISES, so ingestion records the source as "partial" / "failed" (and stops in api mode) instead
of "api" / "empty". A response without `hits` is an error, not an empty day. Pending days still not refreshed
`refresh_overdue_days` (2) after they became due are logged as a WARNING ("HN engagement refresh overdue"):
trends treats engagement older than 23 days as final, so an overdue refresh means that assumption is off.
Preprocessing applies these rows to stories already in the warehouse only, so the refresh never adds or drops a
story (counts do not move after T-7). Tiers and day_rank stay as computed at T-7 (HN stories get nearly all
their points in the first day or two on the front page, so the tiers barely depend on the collection age).
Trends reads engagement only once it is final (trends.engagement_unsettled_days).
HN posts every day, weekends included. HN has no topic tags (only story / ask_hn / show_hn / job / poll);
only stories are queried, so job ads and polls are excluded and Ask/Show HN are kept (`hn_type`).

Record (one per story):
    id            str   Algolia objectID
    kind          str   "post"
    title         str
    text          str   Ask/Show HN text (HTML), usually empty for link posts
    author        str
    created_utc   int   unix seconds
    points        int   popularity signal
    num_comments  int   popularity signal (count only, comment texts are not collected)
    points_pct    float percentile of the story's points among ALL stories (>= min_points) of that day
    pop_tier      str   "high" | "mid" | "low"
    sample_weight float 1 for high / mid, 1 / low_sample_rate for sampled low-tier stories
    day_rank      int   rank by points among that day's collected AI/ML stories (1 = most points)
    hn_type       str   "story" | "ask_hn" | "show_hn"
    url           str   linked URL ("" for Ask HN)
    domain        str   host of the linked URL, e.g. "github.com"
    link_type     str   "research" | "github" | "ai_org" | "social" | "text" | "web"
    link_domains  list[str]  research domains linked, e.g. ["arxiv.org"]
    arxiv_ids     list[str]  arXiv ids linked
    ai_check      str   "domain" | "arxiv_category" | "keyword" | "semantic" | "unverified"
    ai_score      float | None  semantic similarity to the AI/ML anchors (None if not computed)
    permalink     str   https://news.ycombinator.com/item?id=...
    story_id      None  (kept for schema compatibility)
    collected_day str   "YYYY-MM-DD" (UTC day the story was created)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable
from urllib.parse import unquote, urlparse

from rp_common import DATA_ROOT, get_logger

log = get_logger("ingestion")
HN_SEARCH = "https://hn.algolia.com/api/v1/search_by_date"
ARXIV_API = "http://export.arxiv.org/api/query"
ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", re.I)
URL_IN_TEXT_RE = re.compile(r"https?://[^\s\"'<>]+", re.I)

# research venues that are AI/ML by construction
AI_RESEARCH_DOMAINS = ["huggingface.co", "hf.co", "openreview.net", "neurips.cc", "papers.nips.cc", "nips.cc",
                       "icml.cc", "proceedings.mlr.press", "iclr.cc", "aclanthology.org", "thecvf.com",
                       "aaai.org", "ijcai.org", "jmlr.org", "distill.pub", "transformer-circuits.pub",
                       "paperswithcode.com"]
# general research sites: AI papers are common there, but so is everything else -> keyword / semantic decide
GENERAL_RESEARCH_DOMAINS = ["ieee.org", "acm.org", "nature.com", "science.org", "pnas.org", "springer.com",
                            "sciencedirect.com", "semanticscholar.org", "researchgate.net", "biorxiv.org",
                            "ssrn.com", "plos.org", "cell.com"]
RESEARCH_DOMAINS = ["arxiv.org", *AI_RESEARCH_DOMAINS, *GENERAL_RESEARCH_DOMAINS]
DEFAULT_AI_DOMAINS = [*AI_RESEARCH_DOMAINS, "openai.com", "anthropic.com", "deepmind.google", "deepmind.com",
                      "research.google", "ai.google.dev", "cohere.com", "deepseek.com", "ollama.com",
                      "replicate.com", "midjourney.com", "runwayml.com", "lmsys.org", "kaggle.com", "nvidia.ai"]
DEFAULT_AI_TLDS = ["ai"]  # meta.ai, liquid.ai, krea.ai, mistral.ai, x.ai, perplexity.ai, ...
DEFAULT_CATEGORIES = ["cs.LG", "cs.CL", "cs.CV", "cs.AI", "cs.RO", "cs.IR", "cs.NE", "stat.ML"]
DEFAULT_AI_TERMS = [
    # field / techniques
    "ai", "a.i.", "ml", "agi", "artificial intelligence", "machine learning", "deep learning", "neural",
    "neural network", "neural networks", "llm", "llms", "slm", "language model", "language models",
    "foundation model", "foundation models", "transformer", "transformers", "diffusion", "gan", "gans",
    "reinforcement learning", "rlhf", "dpo", "fine-tuning", "fine-tune", "finetuning", "fine tuning", "lora",
    "qlora", "quantization", "distillation", "embedding", "embeddings", "vector database", "rag",
    "retrieval-augmented", "agentic", "ai agent", "ai agents", "multimodal", "vlm", "vision-language",
    "computer vision", "nlp", "natural language processing", "speech recognition", "text-to-speech",
    "text-to-image", "text-to-video", "image generation", "chatbot", "chatbots", "prompt engineering",
    "prompt injection", "jailbreak", "hallucination", "hallucinations", "interpretability",
    "mixture of experts", "moe", "reasoning model", "reasoning models", "chain-of-thought", "pretraining",
    "pre-training", "tokenizer", "backpropagation", "gradient descent", "superintelligence",
    "image model", "image models", "video model", "video models", "world model", "world models",
    "on-device model", "on-device models", "on-device agents", "coding agent", "coding agents", "llm agent",
    "llm agents", "agent framework", "open-weight", "open-weights", "open weights", "model weights",
    "small language model", "vibe coding", "vibe coded", "vibe-coded", "genai", "generative ai",
    "ai-generated", "neural net", "deepfake", "deepfakes", "autoencoder", "sparse autoencoders", "tpu", "tpus",
    # tools / libraries
    "pytorch", "tensorflow", "jax", "onnx", "ggml", "gguf", "llama.cpp", "vllm", "ollama", "langchain",
    "llamaindex", "hugging face", "huggingface", "stable diffusion", "comfyui",
    # models / products / labs
    "gpt", "chatgpt", "openai", "anthropic", "claude", "gemma", "deepmind", "llama", "mistral", "mixtral",
    "deepseek", "qwen", "copilot", "codex", "sora", "midjourney", "dall-e", "alphafold", "alphago",
    "alphazero", "bert", "nanogpt", "whisper.cpp",
    # ambiguous names only as phrases ("Gemini protocol", "to grok", conda's mamba are not AI)
    "google gemini", "gemini pro", "gemini flash", "gemini ultra", "gemini api", "gemini cli", "grok 3",
    "grok 4", "xai grok", "mamba model", "mamba architecture",
]
DEFAULT_ANCHORS = [
    "machine learning research paper", "a new large language model release", "training deep neural networks",
    "AI agents built on language models", "generative AI for images, video or music",
    "computer vision model", "reinforcement learning", "AI safety and alignment",
    "open-source AI model weights", "running LLM inference on GPUs", "AI coding assistant",
    "speech recognition and text-to-speech models", "benchmarking AI models", "artificial intelligence policy",
]
GITHUB_HOSTS = ["github.com", "gitlab.com", "github.io"]
SOCIAL_HOSTS = ["twitter.com", "x.com", "reddit.com", "youtube.com", "youtu.be", "bsky.app", "mastodon.social",
                "threads.net", "linkedin.com"]


# --------------------------------------------------------------------------- HTTP
def _get(url: str, params: dict | None = None, retries: int = 3) -> bytes:
    import urllib.parse
    import urllib.request

    full = f"{url}?{urllib.parse.urlencode(params)}" if params else url
    for attempt in range(retries):
        try:
            req = urllib.request.Request(full, headers={"User-Agent": "researchpulse/0.5 (AC215 course project)"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            log.warning("request failed (%s), retry %d: %s", e, attempt + 1, url)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"API unreachable: {url}")


def _get_json(url: str, params: dict | None = None) -> dict:
    return json.loads(_get(url, params))


# --------------------------------------------------------------------------- pure helpers (unit-tested)
def window(cfg: dict, today: date) -> tuple[date, date]:
    """(first, last) day of the collection window: fixed `start_date` (or the legacy rolling
    `window_start_days_ago`) .. `window_end_days_ago` days before today."""
    last = today - timedelta(days=int(cfg.get("window_end_days_ago", 30)))
    if cfg.get("start_date"):
        # YAML may already parse 2023-09-01 into a date; str() makes both forms work
        return date.fromisoformat(str(cfg["start_date"])), last
    return today - timedelta(days=int(cfg.get("window_start_days_ago", 1095))), last


def needs_refresh(day: date, today: date, refresh_days: int) -> bool:
    """True if a day collected today is still younger than `refresh_days`, i.e. its engagement is not final yet
    and must be fetched again later (0 = no refresh pass, the old single collection at the lag)."""
    return refresh_days > 0 and (today - day).days < refresh_days


def refresh_due(pending: Iterable[str], today: date, refresh_days: int) -> list[date]:
    """Pending days that are now at least `refresh_days` old, oldest first."""
    cutoff = today - timedelta(days=refresh_days)
    return sorted(d for d in (date.fromisoformat(s) for s in pending) if d <= cutoff)


def overdue_days(pending: Iterable[str], today: date, refresh_days: int, grace: int) -> list[date]:
    """Pending days that should have been refreshed more than `grace` days ago, oldest first."""
    return refresh_due(pending, today, refresh_days + grace) if refresh_days > 0 else []


def engagement_rows(hits: list[dict], refreshed_on: date) -> list[dict]:
    """Refresh records: only the id and the current engagement (the schema of hackernews_engagement.jsonl)."""
    return [{"id": h["objectID"], "points": h.get("points") or 0, "num_comments": h.get("num_comments") or 0,
             "collected_day": datetime.fromtimestamp(h["created_at_i"], tz=timezone.utc).date().isoformat(),
             "refreshed_on": refreshed_on.isoformat()} for h in hits]


def target_days(first: date, last: date, done: set[str]) -> list[date]:
    """Days in [first, last] that have not been collected yet, oldest first."""
    days, d = [], first
    while d <= last:
        if d.isoformat() not in done:
            days.append(d)
        d += timedelta(days=1)
    return days


def day_blocks(days: list[date], chunk: int) -> list[list[date]]:
    """Group days into blocks of consecutive dates (at most `chunk` long) -> one API time range each."""
    blocks: list[list[date]] = []
    for d in days:
        if blocks and len(blocks[-1]) < chunk and d - blocks[-1][-1] == timedelta(days=1):
            blocks[-1].append(d)
        else:
            blocks.append([d])
    return blocks


def _parse(url: str):
    """urlparse that never raises: HN text contains broken links such as 'http://[foo' (-> 'Invalid IPv6 URL')."""
    try:
        p = urlparse(url)
        p.hostname  # noqa: B018 - raises ValueError for malformed netlocs
        return p
    except ValueError:
        return urlparse("")


def host_of(url: str) -> str:
    h = (_parse(url).hostname or "").lower()
    return h[4:] if h.startswith("www.") else h


def host_in(host: str, domains: list[str]) -> str | None:
    """The domain that `host` equals or is a subdomain of, else None."""
    for d in domains:
        if host == d or host.endswith("." + d):
            return d
    return None


def is_ai_host(host: str, ai_domains: list[str], ai_tlds: list[str]) -> bool:
    return bool(host_in(host, ai_domains)) or any(host.endswith("." + t) for t in ai_tlds)


def percentile_ranks(points: list[int]) -> list[float]:
    """Share of the day's stories with fewer points (0 = fewest, close to 1 = most); ties share a value."""
    import bisect

    s = sorted(points)
    n = max(len(s), 1)
    return [bisect.bisect_left(s, p) / n for p in points]


def tier_of(pct: float, high_q: float, mid_q: float) -> str:
    return "high" if pct >= high_q else "mid" if pct >= mid_q else "low"


def sampled(story_id: str, rate: float, salt: str = "researchpulse-hn") -> bool:
    """Deterministic Bernoulli(rate) draw from a hash of the id (same answer on every re-run)."""
    h = int(hashlib.sha256(f"{salt}:{story_id}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < rate


def apply_tiers(hits: list[dict], high_q: float, mid_q: float, rate: float) -> list[dict]:
    """Assign day-relative popularity tiers; keep high + mid, a `rate` sample of low (weight 1 / rate)."""
    by_day: dict[str, list[dict]] = {}
    for h in hits:
        h["_day"] = datetime.fromtimestamp(h["created_at_i"], tz=timezone.utc).date().isoformat()
        by_day.setdefault(h["_day"], []).append(h)
    kept = []
    for group in by_day.values():
        for h, pct in zip(group, percentile_ranks([g.get("points") or 0 for g in group])):
            h["_pct"], h["_tier"] = round(pct, 4), tier_of(pct, high_q, mid_q)
            if h["_tier"] != "low":
                h["_w"] = 1.0
            elif rate > 0 and sampled(h["objectID"], rate):
                h["_w"] = round(1.0 / rate, 4)
            else:
                continue
            kept.append(h)
    return kept


def research_links(urls: Iterable[str], domains: list[str]) -> list[str]:
    found = []
    for u in urls:
        d = host_in(host_of(u), domains)
        if d and d not in found:
            found.append(d)
    return found


def story_urls(hit: dict) -> list[str]:
    urls = [hit.get("url") or ""]
    urls += URL_IN_TEXT_RE.findall((hit.get("story_text") or "").replace("&#x2F;", "/"))
    return [u for u in urls if u]


def arxiv_ids_in(urls: Iterable[str]) -> list[str]:
    return sorted({m for u in urls for m in ARXIV_ID_RE.findall(u)})


def is_ai_paper(categories: list[str], allowed: list[str]) -> bool:
    return any(c in allowed for c in categories)


def link_type(url: str, research: list[str], ai_domains: list[str], ai_tlds: list[str] = DEFAULT_AI_TLDS) -> str:
    if not url:
        return "text"
    h = host_of(url)
    if host_in(h, research):
        return "research"
    if host_in(h, GITHUB_HOSTS):
        return "github"
    if is_ai_host(h, ai_domains, ai_tlds):
        return "ai_org"
    if host_in(h, SOCIAL_HOSTS):
        return "social"
    return "web"


def url_words(url: str) -> str:
    """Host + path of a URL as plain words: github.com/ggml-org/llama.cpp -> 'github.com ggml org llama.cpp'."""
    p = _parse(url)
    return re.sub(r"[/_\-+=?&#%]+", " ", f"{p.hostname or ''} {unquote(p.path)}")


def compile_terms(terms: list[str]) -> re.Pattern:
    """One case-insensitive whole-word / whole-phrase regex ("AI" matches, "said" / "email" do not)."""
    alts = sorted({re.escape(t.lower()) for t in terms}, key=len, reverse=True)
    return re.compile(r"(?<![\w.])(?:" + "|".join(alts) + r")(?![\w])", re.I)


def has_ai_term(text: str, pattern: re.Pattern) -> bool:
    return bool(pattern.search(text or ""))


def ai_check(*, domain_hit: bool, arxiv_ids: list[str], cats: dict | None, allowed: list[str],
             keyword_hit: bool, score: float | None, threshold: float) -> str | None:
    """Why a story counts as AI/ML, or None if it does not (-> dropped). First matching rule wins."""
    if domain_hit:
        return "domain"
    if arxiv_ids and cats is not None and any(is_ai_paper(cats.get(a, []), allowed) for a in arxiv_ids):
        return "arxiv_category"
    if keyword_hit:
        return "keyword"
    if score is not None and score >= threshold:
        return "semantic"
    if arxiv_ids and cats is None:
        return "unverified"  # arXiv lookup failed: keep rather than silently lose a paper story
    return None


def add_day_rank(stories: list[dict]) -> None:
    """Rank stories by points within each UTC day (1 = most points)."""
    by_day: dict[str, list[dict]] = {}
    for s in stories:
        by_day.setdefault(s["_day"], []).append(s)
    for group in by_day.values():
        for i, s in enumerate(sorted(group, key=lambda s: -(s.get("points") or 0)), start=1):
            s["_rank"] = i


# --------------------------------------------------------------------------- state
def _state_path() -> Path:
    """Authoritative HN state: done days + days still waiting for the engagement refresh, in one object."""
    return DATA_ROOT / "state" / "hackernews_state.json"


def _legacy_done_path() -> Path:
    """Pre-MS5 state (a plain list of done days); still written as a mirror so older images keep working."""
    return DATA_ROOT / "state" / "hackernews_days.json"


def _legacy_pending_path() -> Path:
    """Pending file of the first MS5 version (never deployed); read once for migration only."""
    return DATA_ROOT / "state" / "hackernews_refresh_pending.json"


def load_state() -> dict[str, set[str]]:
    """{"done": set, "refresh_pending": set}; migrates from the legacy files when the new one does not exist."""
    p = _state_path()
    if p.exists():
        raw = json.loads(p.read_text())
        return {"done": set(raw.get("done", [])), "refresh_pending": set(raw.get("refresh_pending", []))}
    done = set(json.loads(_legacy_done_path().read_text())) if _legacy_done_path().exists() else set()
    pending = set(json.loads(_legacy_pending_path().read_text())) if _legacy_pending_path().exists() else set()
    return {"done": done, "refresh_pending": pending & done}


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)  # atomic on POSIX: readers see the old or the new file, never half of one


def update_state(done_add: Iterable[str] = (), pending_add: Iterable[str] = (),
                 pending_remove: Iterable[str] = ()) -> dict[str, set[str]]:
    """Apply one change to done / refresh_pending in a single atomic write (+ the legacy done mirror)."""
    st = load_state()
    st["done"] |= set(done_add)
    st["refresh_pending"] = (st["refresh_pending"] | set(pending_add)) - set(pending_remove)
    _write_atomic(_state_path(), json.dumps({"version": 2, "done": sorted(st["done"]),
                                             "refresh_pending": sorted(st["refresh_pending"])}, indent=0))
    _write_atomic(_legacy_done_path(), json.dumps(sorted(st["done"]), indent=0))
    return st


def load_done() -> set[str]:
    return load_state()["done"]


def load_pending() -> set[str]:
    """Days collected before their engagement was final, waiting for the refresh pass."""
    return load_state()["refresh_pending"]


def mark_done(days: Iterable[str]) -> None:
    update_state(done_add=days)


# --------------------------------------------------------------------------- external lookups
def arxiv_categories(ids: list[str]) -> dict[str, list[str]]:
    """{arxiv_id: [categories]} via the arXiv API, 100 ids per request (1 request / 3 s policy)."""
    import xml.etree.ElementTree as ET

    ns = {"a": "http://www.w3.org/2005/Atom"}
    out: dict[str, list[str]] = {}
    for i in range(0, len(ids), 100):
        batch = ids[i:i + 100]
        root = ET.fromstring(_get(ARXIV_API, {"id_list": ",".join(batch), "max_results": len(batch)}))
        for e in root.findall("a:entry", ns):
            aid = re.sub(r"v\d+$", "", (e.findtext("a:id", "", ns) or "").rsplit("/", 1)[-1])
            out[aid] = [c.get("term") for c in e.findall("a:category", ns)]
        time.sleep(3)
    return out


class SemanticScorer:
    """Max cosine similarity of a title to the AI/ML anchor sentences (MiniLM via fastembed).

    If the model cannot be loaded (no network on first run, etc.) scoring is disabled and the
    keyword rules still apply; the run logs a warning instead of failing.
    """

    def __init__(self, anchors: list[str], model: str):
        self.ok, self._anchors = False, None
        try:
            import numpy as np
            from rp_common.embeddings import Embedder

            self._np = np
            self._emb = Embedder("fastembed", model)
            self._anchors = self._unit(self._emb.embed(anchors))
            self.ok = True
        except Exception as e:  # noqa: BLE001
            log.warning("semantic AI check disabled (%s): keyword / domain rules only", e)

    def _unit(self, m):
        return m / (self._np.linalg.norm(m, axis=1, keepdims=True) + 1e-9)

    def scores(self, titles: list[str]) -> list[float | None]:
        if not self.ok or not titles:
            return [None] * len(titles)
        sims = self._unit(self._emb.embed(titles)) @ self._anchors.T
        return [round(float(x), 4) for x in sims.max(axis=1)]


# --------------------------------------------------------------------------- collection
def _fetch_range(start: int, end: int, min_points: int) -> list[dict]:
    """All stories with created_at in [start, end) and points >= min_points (splits ranges > 1000 hits)."""
    params = {"tags": "story", "hitsPerPage": 1000,
              "numericFilters": f"created_at_i>={start},created_at_i<{end},points>={min_points}"}
    data = _get_json(HN_SEARCH, {**params, "page": 0})
    time.sleep(0.2)
    if data.get("nbHits", 0) > 900 and end - start > 3600:  # Algolia returns at most 1000 hits per query
        mid = (start + end) // 2
        return _fetch_range(start, mid, min_points) + _fetch_range(mid, end, min_points)
    if not isinstance(data.get("hits"), list):
        raise ValueError(f"unexpected Algolia response without 'hits' (keys: {sorted(data)[:8]})")
    return data["hits"]


def _classify(hits: list[dict], cfg: dict, scorer: SemanticScorer, pattern: re.Pattern) -> list[dict]:
    ai_domains = cfg.get("ai_domains") or DEFAULT_AI_DOMAINS
    ai_tlds = cfg.get("ai_tlds") if cfg.get("ai_tlds") is not None else DEFAULT_AI_TLDS
    allowed = cfg.get("arxiv_categories") or DEFAULT_CATEGORIES
    threshold = float(cfg.get("semantic_threshold", 0.45))
    threshold_research = float(cfg.get("semantic_threshold_research", 0.35))
    for h in hits:
        urls = story_urls(h)
        h["_links"] = research_links(urls, RESEARCH_DOMAINS)
        h["_arxiv"] = arxiv_ids_in(urls)
        h["_domain_hit"] = any(is_ai_host(host_of(u), ai_domains, ai_tlds) for u in urls)
        h["_general_research"] = any(host_in(host_of(u), GENERAL_RESEARCH_DOMAINS) for u in urls)
        h["_kw"] = has_ai_term(f"{h.get('title') or ''} {' '.join(url_words(u) for u in urls)}", pattern)
    need_ids = sorted({a for h in hits if not h["_domain_hit"] for a in h["_arxiv"]})
    cats: dict | None = {}
    if need_ids:
        try:
            cats = arxiv_categories(need_ids)
        except Exception as e:  # noqa: BLE001
            log.warning("arXiv category lookup failed (%s)", e)
            cats = None
    # semantic score only where no cheaper rule already decided
    todo = [h for h in hits if not (h["_domain_hit"] or h["_kw"])]
    for h, s in zip(todo, scorer.scores([h.get("title") or "" for h in todo])):
        h["_score"] = s
    kept = []
    for h in hits:
        why = ai_check(domain_hit=h["_domain_hit"], arxiv_ids=h["_arxiv"], cats=cats, allowed=allowed,
                       keyword_hit=h["_kw"], score=h.get("_score"),
                       threshold=threshold_research if h["_general_research"] else threshold)
        if why:
            h["_ai_check"] = why
            kept.append(h)
    return kept


def _record(h: dict, ai_domains: list[str]) -> dict:
    tags = h.get("_tags") or []
    url = h.get("url") or ""
    return {
        "id": h["objectID"], "kind": "post", "title": h.get("title") or "", "text": h.get("story_text") or "",
        "author": h.get("author"), "created_utc": h["created_at_i"], "points": h.get("points") or 0,
        "num_comments": h.get("num_comments") or 0, "points_pct": h["_pct"], "pop_tier": h["_tier"],
        "sample_weight": h["_w"], "day_rank": h["_rank"],
        "hn_type": "ask_hn" if "ask_hn" in tags else "show_hn" if "show_hn" in tags else "story",
        "url": url, "domain": host_of(url), "link_type": link_type(url, RESEARCH_DOMAINS, ai_domains),
        "link_domains": h["_links"], "arxiv_ids": h["_arxiv"], "ai_check": h["_ai_check"],
        "ai_score": h.get("_score"), "permalink": f"https://news.ycombinator.com/item?id={h['objectID']}",
        "story_id": None, "collected_day": h["_day"],
    }


def recent_records(cfg: dict, days: list[date]) -> list[dict]:
    """The AI/ML stories of `days` (consecutive, oldest first) as they are NOW: same filter, tiers and record as
    collect(), but no state is read or written. For the fresh feed of the hot list (ingestion/fresh.py), which fetches
    the same days again every night. An API failure raises."""
    if not days:
        return []
    tiers = cfg.get("tiers") or {}
    scorer = SemanticScorer(cfg.get("semantic_anchors") or DEFAULT_ANCHORS,
                            cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
    start = int(datetime(days[0].year, days[0].month, days[0].day, tzinfo=timezone.utc).timestamp())
    end = int(datetime(days[-1].year, days[-1].month, days[-1].day, tzinfo=timezone.utc).timestamp()) + 86400
    hits = _fetch_range(start, end, int(cfg.get("min_points", 2)))
    candidates = apply_tiers(hits, float(tiers.get("high_quantile", 0.95)), float(tiers.get("mid_quantile", 0.75)),
                             float(tiers.get("low_sample_rate", 0.2)))
    kept = _classify(candidates, cfg, scorer, compile_terms(cfg.get("ai_terms") or DEFAULT_AI_TERMS))
    add_day_rank(kept)
    log.info("HN fresh %s..%s: %d stories, %d after tier sampling, %d AI/ML kept", days[0], days[-1], len(hits),
             len(candidates), len(kept))
    ai_domains = cfg.get("ai_domains") or DEFAULT_AI_DOMAINS
    return [_record(h, ai_domains) for h in kept]


def collect(cfg: dict, today: date | None = None) -> Iterable[dict]:
    ai_domains = cfg.get("ai_domains") or DEFAULT_AI_DOMAINS
    pattern = compile_terms(cfg.get("ai_terms") or DEFAULT_AI_TERMS)
    min_points = int(cfg.get("min_points", 2))
    tiers = cfg.get("tiers") or {}
    high_q, mid_q = float(tiers.get("high_quantile", 0.95)), float(tiers.get("mid_quantile", 0.75))
    rate = float(tiers.get("low_sample_rate", 0.2))
    refresh_days = int(cfg.get("engagement_refresh_days_ago", 0))
    today = today or datetime.now(timezone.utc).date()
    first, last = window(cfg, today)
    days = target_days(first, last, set() if os.environ.get("HN_FORCE_REFETCH") == "1" else load_done())
    days = days[: cfg.get("max_days_per_run", 1100)]
    if not days:
        log.info("HN: every day in the window is already collected -> nothing to do")
        return
    log.info("HN: collecting %d day(s) %s .. %s (points >= %d)", len(days), days[0], days[-1], min_points)
    scorer = SemanticScorer(cfg.get("semantic_anchors") or DEFAULT_ANCHORS,
                            cfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"))
    failed: list[str] = []
    for block in day_blocks(days, cfg.get("chunk_days", 7)):
        start = int(datetime(block[0].year, block[0].month, block[0].day, tzinfo=timezone.utc).timestamp())
        end = int(datetime(block[-1].year, block[-1].month, block[-1].day, tzinfo=timezone.utc).timestamp()) + 86400
        try:
            hits = _fetch_range(start, end, min_points)
            candidates = apply_tiers(hits, high_q, mid_q, rate)  # sample BEFORE the (costlier) AI checks
            kept = _classify(candidates, cfg, scorer, pattern)
            add_day_rank(kept)
            records = [_record(h, ai_domains) for h in kept]
        except Exception as e:  # noqa: BLE001 - one bad block must not lose the whole backfill
            log.error("HN %s..%s failed (%s: %s) -> not marked done, retried next run", block[0], block[-1],
                      type(e).__name__, e)
            failed.append(f"{block[0]}..{block[-1]}")
            continue
        yield from records
        # done + "refresh later" (days whose engagement is not final yet) in ONE atomic state write
        update_state(done_add=[d.isoformat() for d in block],
                     pending_add=[d.isoformat() for d in block if needs_refresh(d, today, refresh_days)])
        by_rule: dict[str, int] = {}
        for h in kept:
            by_rule[h["_ai_check"]] = by_rule.get(h["_ai_check"], 0) + 1
        log.info("HN %s..%s: %d stories >= %d points, %d after tier sampling, %d AI/ML kept %s", block[0],
                 block[-1], len(hits), min_points, len(candidates), len(kept), by_rule)
    if failed:  # after the good blocks are written: ingestion then reports "partial" / "failed", not "api"
        raise RuntimeError(f"HN: {len(failed)} block(s) failed and stay undone: {', '.join(failed[:5])}")


def refresh_engagement(cfg: dict, today: date | None = None) -> Iterable[dict]:
    """Second pass (written to hackernews_engagement.jsonl by ingestion/main.py): for every pending day that is now
    `engagement_refresh_days_ago` (30) days old, query the day's stories again and yield their current points /
    num_comments. No tiers, no AI/ML check: preprocessing only updates stories that are already in the warehouse,
    so the stories kept at T-7 (and with them every count) stay the same."""
    refresh_days = int(cfg.get("engagement_refresh_days_ago", 0))
    if refresh_days <= 0:
        return
    today = today or datetime.now(timezone.utc).date()
    due = refresh_due(load_pending(), today, refresh_days)
    if not due:
        log.info("HN refresh: no collected day has turned %d days old yet -> nothing to do", refresh_days)
        return
    min_points = int(cfg.get("min_points", 2))
    log.info("HN refresh: engagement of %d day(s) %s .. %s", len(due), due[0], due[-1])
    failed: list[str] = []
    for block in day_blocks(due, cfg.get("chunk_days", 7)):
        start = int(datetime(block[0].year, block[0].month, block[0].day, tzinfo=timezone.utc).timestamp())
        end = int(datetime(block[-1].year, block[-1].month, block[-1].day, tzinfo=timezone.utc).timestamp()) + 86400
        try:
            rows = engagement_rows(_fetch_range(start, end, min_points), today)
        except Exception as e:  # noqa: BLE001 - keep the days pending, retried next run
            log.error("HN refresh %s..%s failed (%s: %s) -> still pending", block[0], block[-1], type(e).__name__, e)
            failed.append(f"{block[0]}..{block[-1]}")
            continue
        yield from rows
        update_state(pending_remove=[d.isoformat() for d in block])
        log.info("HN refresh %s..%s: %d stories", block[0], block[-1], len(rows))
    overdue = overdue_days(load_pending(), today, refresh_days, int(cfg.get("refresh_overdue_days", 2)))
    if overdue:
        log.warning("HN engagement refresh overdue: %d day(s) still pending more than %d days after they were due "
                    "(oldest %s); trends treats their engagement as final", len(overdue),
                    int(cfg.get("refresh_overdue_days", 2)), overdue[0])
    if failed:  # the good blocks are written and cleared; ingestion reports "partial" / "failed"
        raise RuntimeError(f"HN refresh: {len(failed)} block(s) failed and stay pending: {', '.join(failed[:5])}")
