"""Hugging Face blog posts and community articles (https://huggingface.co/blog): metadata from the list API, body
from the article page.

Two JSON list endpoints (public, undocumented; field names checked against a live response on 2026-11-30):

  section "main"       GET /api/blog?p=<page>                       -> {"allBlogs": [...], "numTotalItems", "pageIndex"}
                       Hugging Face's own posts (`canonical: true`, the ones in github.com/huggingface/blog) plus
                       articles of Team / Enterprise organisations (allenai, ibm-granite, nvidia, ...). ~920 posts
                       since 2020, 14 per page.
  section "community"  GET /api/blog/community?sort=recent&p=<page>  -> {"posts": [...], "numTotalItems", "pageIndex"}
                       Articles any user or organisation can publish. ~4,200 posts, 20 per page. Noisy (ads, SEO pages,
                       non-English posts, most with 0 upvotes), so two filters apply (WHAT IS KEPT).

Both lists are newest first and have no date parameter, so a run pages from the newest post down to the oldest day
it still needs. The lists are ~280 requests for the whole history, so (unlike arXiv / Daily Papers) there is no
separate history import: the first run collects everything from `start_date`.

ARTICLE BODY (`fetch_body: true`): the lists return titles only, and there is no JSON endpoint for one article, so
the body is read from the article's HTML page (one request per kept article: ~2,900 for the history, about half an
hour; a nightly run a handful). Only the text of paragraphs, headings, list items and quotes inside the page's
`blog-content` block is taken (no code blocks, no navigation). The whole text is stored (`body_max_chars: 0`): the
raw snapshot keeps the complete article and preprocessing cuts it to its own `max_chars`. A page that cannot be read
or has no such block gives `text: ""` and the article is still kept with its title; `max_consecutive_body_failures`
failures in a row stop the run (Hugging Face is down or the page layout changed) before any day is marked done.

WHEN: the same lagged, state-tracked window as the other sources. A run collects the days from `start_date` up to
`window_end_days_ago` days ago that are not in data/state/hf_articles_days.json yet. Days are marked done only after
the paging finished without an error, so a failed run is simply repeated (duplicates settle on post_id downstream).
With a 7-day lag `likes_7d` is the number of upvotes of the post's first week, which is comparable between posts;
`likes` of posts collected by the first (history) run is the total at collection time, not an as-of value.

WHAT IS KEPT
  * main: everything, except posts that carry one of `exclude_tags` (default: partnerships = vendor announcements).
    Only Hugging Face's own posts have tags; organisation articles have none and are always kept.
  * community: posts with at least `community.min_upvotes` (2) upvotes. A post that is also in the main section is
    yielded once, as "main".
  * No limit per author by default. One account can post many articles in a day (a hackathon organisation posted 10,
    NVIDIA 7 on a launch day), but whether that inflates a topic depends on the topic: NVIDIA's 7 were about 7
    different subjects. So the limit belongs in trend-scoring, per (author, day, topic), where the topic is known.
    `community.max_per_author_per_day` (default 0 = off) can still cap an author's posts of a day here, keeping the
    most upvoted ones.

Record (one per article) - preprocessing.normalize_hf_articles():
    id            str   "article:<path after /blog/>", e.g. "article:nvidia/autofa" or "article:training-swarms"
    kind          str   "article"
    section       str   "main" | "community"
    title         str
    text          str   article body as plain text, complete ("" if fetch_body is off or the page failed)
    author        str   first author: user or organisation name
    author_type   str   "user" | "org"
    author_plan   str | None   the organisation's Hugging Face plan: "enterprise" | "team" | "plus" | None (users and
                        organisations without a paid plan). Value at collection time. Used downstream to tell
                        organisations with a paid plan from other accounts (preprocessing: community hf/org).
    author_followers int | None   follower count of the author (user or organisation) at collection time
    canonical     bool  True = a post of the official Hugging Face blog
    created_at    str   ISO 8601 (publishedAt)
    likes         int   upvotes at collection time
    likes_7d      int   upvotes of the last 7 days at collection time
    tags          list[str]   the post's own tags ([] for organisation and community articles)
    categories    list[str]   the tags that are one of the site's categories (CV, NLP, ethics, ...; SITE_CATEGORIES)
    url           str   https://huggingface.co/blog/...
"""

from __future__ import annotations

import datetime as dt
import json
import time
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Iterable

from rp_common import DATA_ROOT, get_logger

from ingestion.sources import huggingface as hf

log = get_logger("ingestion")

# The category filter bar of huggingface.co/blog (the `tags` list of the /api/blog response, 2026-11-30).
SITE_CATEGORIES = (
    "community", "guide", "open-source-collab", "partnerships", "research", "nlp", "audio", "cv", "rl", "ethics",
    "diffusion", "game-dev", "rlhf", "leaderboard", "case-studies", "lerobot", "inference-providers",
)
# section -> (path, fixed query parameters, key of the list in the response)
SECTIONS = {
    "main": ("/api/blog", {}, "allBlogs"),
    "community": ("/api/blog/community", {"sort": "recent"}, "posts"),
}


# --------------------------------------------------------------------------- day state (same scheme as huggingface.py)
def state_path(root: Path | None = None) -> Path:
    return (root or DATA_ROOT) / "state" / "hf_articles_days.json"


def load_done(root: Path | None = None) -> set[str]:
    p = state_path(root)
    return set(json.loads(p.read_text())) if p.exists() else set()


def mark_done(days: Iterable[str], root: Path | None = None) -> None:
    p = state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(sorted(load_done(root) | set(days)), indent=0))


# --------------------------------------------------------------------------- records
def _day(item: dict[str, Any]) -> str:
    return str(item.get("publishedAt") or "")[:10]


def article_row(item: dict[str, Any], section: str) -> dict[str, Any]:
    url = item.get("url") or ""
    path = url.split("/blog/", 1)[1] if "/blog/" in url else ""
    authors = item.get("authorsData") or []
    first = authors[0] if authors and isinstance(authors[0], dict) else {}
    tags = [str(t) for t in (item.get("tags") or []) if t]
    return {
        "id": f"article:{path}" if path else None,
        "kind": "article",
        "section": section,
        "title": item.get("title") or "",
        "text": "",
        "author": first.get("name") or first.get("fullname"),
        "author_type": first.get("type"),
        "author_plan": (first.get("plan") or item.get("orgPlan") or None) if first.get("type") == "org" else None,
        "author_followers": first.get("followerCount"),
        "canonical": bool(item.get("canonical")),
        "created_at": item.get("publishedAt"),
        "likes": int(item.get("upvotes") or 0),
        "likes_7d": int(item.get("upvotes7d") or 0),
        "tags": tags,
        "categories": [t for t in tags if t.lower() in SITE_CATEGORIES],
        "url": f"{hf.BASE_URL}{url}" if url else None,
    }


def keep(row: dict[str, Any], cfg: dict) -> bool:
    """The filter rules of the module docstring (WHAT IS KEPT)."""
    if not row["id"] or not row["title"] or not row["created_at"]:
        return False
    excluded = {str(t).lower() for t in cfg.get("exclude_tags", ["partnerships"])}
    if excluded & {t.lower() for t in row["tags"]}:
        return False
    if row["section"] == "community":
        return row["likes"] >= int((cfg.get("community") or {}).get("min_upvotes", 2))
    return True


def cap_per_author_day(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    """At most `cap` rows per (author, UTC day): the most upvoted, ties broken by the newest. Order is kept.
    cap <= 0 switches the limit off. A day is always collected in one run, so the result does not depend on how
    the days are spread over runs."""
    if cap <= 0:
        return rows
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in rows:
        if r["author"]:
            groups.setdefault((r["author"], r["created_at"][:10]), []).append(r)
    dropped: set[str] = set()
    for group in groups.values():
        ranked = sorted(group, key=lambda r: (r["likes"], r["created_at"]), reverse=True)
        dropped.update(r["id"] for r in ranked[cap:])
    return [r for r in rows if r["id"] not in dropped]


# --------------------------------------------------------------------------- article body (HTML page)
BODY_TAGS = {"p", "h2", "h3", "h4", "li", "blockquote"}   # text is taken only inside these ...
VOID_TAGS = {"br", "img", "hr", "input", "meta", "link", "source", "wbr", "area", "col", "embed", "track"}
SKIP_TAGS = {"pre", "script", "style", "svg", "button", "nav"}   # ... and never inside these (code, icons)


class _BodyParser(HTMLParser):
    """Text of the BODY_TAGS elements inside the first element whose class list contains `blog-content`.
    The block also holds the "Back to Articles" link, the title, the date, the authors and the upvote button; none
    of them is in a BODY_TAGS element, so they are left out without knowing the page's class names. Page widgets
    (elements with a `data-target` attribute, e.g. the table of contents "SideNavigation") are skipped as a whole."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root: str | None = None   # tag name of the blog-content element while inside it
        self.root_depth = 0            # nesting of that tag name inside the block (to find its own end tag)
        self.done = False
        self.body = 0                  # > 0 inside a BODY_TAGS element
        self.skip = 0                  # > 0 inside a SKIP_TAGS element
        self.widget: str | None = None  # tag name of the widget (data-target) element being skipped
        self.widget_depth = 0
        self.blocks: list[str] = []
        self.cur: list[str] = []

    def handle_starttag(self, tag, attrs):
        if self.done:
            return
        if self.root is None:
            if "blog-content" in (dict(attrs).get("class") or "").split():
                self.root = tag
            return
        if tag == self.root:
            self.root_depth += 1
        if self.widget is not None:
            self.widget_depth += tag == self.widget
            return
        if "data-target" in dict(attrs) and tag not in VOID_TAGS:
            self.widget, self.widget_depth = tag, 0
            return
        if tag in SKIP_TAGS:
            self.skip += 1
        elif tag in BODY_TAGS:
            if self.body == 0:
                self.cur = []
            else:
                self.cur.append(" ")  # nested block (list in a list item): keep the words apart
            self.body += 1

    def handle_endtag(self, tag):
        if self.done or self.root is None:
            return
        if self.widget is not None:
            if tag == self.widget:
                if self.widget_depth == 0:
                    self.widget = None
                else:
                    self.widget_depth -= 1
        elif tag in SKIP_TAGS:
            self.skip = max(0, self.skip - 1)
        elif tag in BODY_TAGS and self.body:
            self.body -= 1
            self.cur.append(" ")
            if self.body == 0:
                text = " ".join("".join(self.cur).split())
                if text:
                    self.blocks.append(text)
        if tag == self.root:
            if self.root_depth == 0:
                self.done = True
            else:
                self.root_depth -= 1

    def handle_data(self, data):
        if self.root is not None and not self.done and self.widget is None and self.body and not self.skip:
            self.cur.append(data)


def extract_body(html: str, max_chars: int = 0) -> str:
    """Plain text of an article page's body, one line per paragraph / heading / list item ("" if not found).
    max_chars > 0 cuts the text; 0 keeps all of it."""
    parser = _BodyParser()
    try:
        parser.feed(html)
    except Exception:  # noqa: BLE001 - a malformed page gives what was read so far
        pass
    # a nested list item repeats inside its parent item: drop a block that the previous one already contains
    out: list[str] = []
    for b in parser.blocks:
        if not (out and b in out[-1]):
            out.append(b)
    return "\n".join(out)[:max_chars] if max_chars > 0 else "\n".join(out)


def _get_text(url: str, retries: int = 3, timeout: int = 30) -> str:
    """GET an HTML page. Retries on 429 / 5xx / network errors; anything else is an HfApiError."""
    last_err: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, headers={**hf._headers(), "Accept": "text/html"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if e.code == 429 or 500 <= e.code < 600:
                time.sleep(int(e.headers.get("Retry-After", 2 * (attempt + 1))) if e.code == 429 else 2 * (attempt + 1))
                last_err = e
                continue
            raise hf.HfApiError(f"GET {url} -> HTTP {e.code}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            last_err = e
            time.sleep(2 * (attempt + 1))
    raise hf.HfApiError(f"GET {url} failed after {retries} attempts: {last_err}")


def with_bodies(rows: list[dict[str, Any]], cfg: dict) -> Iterable[dict[str, Any]]:
    """Yield the rows with `text` filled from each article's page. One failed page leaves text empty;
    `max_consecutive_body_failures` in a row raise, so an outage does not store a run of empty articles."""
    max_chars = int(cfg.get("body_max_chars", 0))
    max_fail = int(cfg.get("max_consecutive_body_failures", 10))
    delay = float(cfg.get("body_delay_seconds", 0.2))
    failed = empty = streak = 0
    for i, row in enumerate(rows):
        try:
            row["text"] = extract_body(_get_text(row["url"]), max_chars)
            streak = 0
            empty += not row["text"]
        except hf.HfApiError as e:
            failed += 1
            streak += 1
            log.warning("hf_articles: body of %s not read (%s)", row["id"], e)
            if streak >= max_fail:
                raise hf.HfApiError(f"{streak} article pages in a row could not be read, last: {e}") from e
        yield row
        if (i + 1) % 200 == 0:
            log.info("hf_articles: %d / %d article pages read", i + 1, len(rows))
        if delay:
            time.sleep(delay)
    if rows:
        log.info("hf_articles: %d article pages read, %d failed, %d without a body block", len(rows), failed, empty)


# --------------------------------------------------------------------------- paging
def _pages(section: str, first_day: str, cfg: dict) -> Iterable[list[dict]]:
    """Pages of one section, newest first, until a page holds only posts older than `first_day` (YYYY-MM-DD)."""
    path, params, key = SECTIONS[section]
    max_pages = int(cfg.get("max_pages", 400))
    delay = float(cfg.get("delay_seconds", 0.5))
    for page in range(max_pages):
        data = hf._get_json(path, {**params, "p": page})
        # If the page parameter were ignored, every request would return page 0 and the loop would never end.
        got = data.get("pageIndex") if isinstance(data, dict) else None
        if got is not None and int(got) != page:
            raise hf.HfApiError(f"{path}: asked for page {page}, got pageIndex={got} (page parameter changed?)")
        items = (data.get(key) or []) if isinstance(data, dict) else []
        if not items:
            return
        yield items
        days = [d for d in map(_day, items) if d]
        if days and max(days) < first_day:
            return
        if delay:
            time.sleep(delay)
    log.warning("hf_articles %s: stopped at max_pages=%d before reaching %s (older posts not collected)",
                section, max_pages, first_day)


# --------------------------------------------------------------------------- entry point
def collect(cfg: dict, today: dt.date | None = None, root: Path | None = None) -> Iterable[dict]:
    start = dt.date.fromisoformat(str(cfg.get("start_date", "2023-09-01")))
    today = today or dt.datetime.now(dt.timezone.utc).date()
    last = today - dt.timedelta(days=int(cfg.get("window_end_days_ago", 7)))
    wanted = {d.isoformat() for d in hf.target_days(start, last, load_done(root))}
    if not wanted:
        log.info("hf_articles: every day up to %s is already collected -> nothing to do", last)
        return
    first_day = min(wanted)
    sections = ["main"] + (["community"] if (cfg.get("community") or {}).get("enabled", True) else [])
    log.info("hf_articles: collecting %d day(s) %s .. %s from %s", len(wanted), first_day, max(wanted), sections)
    seen: set[str] = set()
    counts = {s: 0 for s in sections}
    author_cap = int((cfg.get("community") or {}).get("max_per_author_per_day", 0))
    for section in sections:  # "main" first, so a post that is in both lists is recorded as main
        rows = []
        for items in _pages(section, first_day, cfg):
            for item in items:
                if _day(item) not in wanted:
                    continue
                row = article_row(item, section)
                if row["id"] in seen or not keep(row, cfg):
                    continue
                seen.add(row["id"])
                rows.append(row)
        if section == "community":
            n = len(rows)
            rows = cap_per_author_day(rows, author_cap)
            if n > len(rows):
                log.info("hf_articles community: %d posts over max_per_author_per_day=%d dropped", n - len(rows),
                         author_cap)
        counts[section] = len(rows)
        yield from (with_bodies(rows, cfg) if cfg.get("fetch_body", False) else rows)
    # Only reached when every page was read: an exception above leaves the state untouched (run repeated next time).
    mark_done(wanted, root)
    log.info("hf_articles: %s", ", ".join(f"{s} {n}" for s, n in counts.items()))
