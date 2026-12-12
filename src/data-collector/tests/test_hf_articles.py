# Tests ingestion.sources.hf_articles (Hugging Face blog + community articles collector).
# No network: monkeypatch replaces huggingface._get_json with canned pages shaped like the live /api/blog and
# /api/blog/community responses (2026-11-30); the day state lives under pytest's tmp_path, never data/.
# Run only this file: just test -k test_hf_articles   (no Docker: just test-local -k test_hf_articles)
"""Hugging Face articles collector: paging, lagged window, filters, state (no network)."""
from datetime import date

import pytest

from ingestion.sources import hf_articles as art
from ingestion.sources import huggingface as hf

CFG = {"start_date": "2026-11-01", "window_end_days_ago": 7, "delay_seconds": 0,
       "exclude_tags": ["partnerships"], "community": {"enabled": True, "min_upvotes": 2}}
TODAY = date(2026, 11, 30)  # window ends 2026-11-23


def post(url, day, upvotes=5, tags=None, canonical=False, name="nvidia", kind="org", plan="plus"):
    d = {"_id": url, "slug": url.rsplit("/", 1)[-1], "title": f"Title of {url}", "url": url,
         "publishedAt": f"{day}T10:00:00.000Z", "upvotes": upvotes, "upvotes7d": min(upvotes, 3),
         "canonical": canonical, "authorsData": [{"name": name, "fullname": name.title(), "type": kind}]}
    if kind == "org":
        d["authorsData"][0].update(plan=plan, followerCount=1200)
    if tags is not None:
        d["tags"] = tags
    return d


def fake_api(main_pages, community_pages, calls=None):
    """_get_json stand-in: main_pages / community_pages are lists of pages (lists of posts)."""
    def get(path, params=None):
        if calls is not None:
            calls.append((path, dict(params or {})))
        pages, key = (community_pages, "posts") if path.endswith("/community") else (main_pages, "allBlogs")
        p = params["p"]
        return {key: pages[p] if p < len(pages) else [], "pageIndex": p, "numTotalItems": sum(map(len, pages))}
    return get


# The record keeps the site's fields; id = path after /blog/, categories = the tags that are site categories.
def test_article_row_shape():
    row = art.article_row(post("/blog/training-swarms", "2026-11-26", upvotes=56, tags=["rl", "trl", "agents"],
                               canonical=True, name="burtenshaw", kind="user"), "main")
    assert row == {"id": "article:training-swarms", "kind": "article", "section": "main",
                   "title": "Title of /blog/training-swarms", "text": "", "author": "burtenshaw",
                   "author_type": "user", "author_plan": None, "author_followers": None, "canonical": True, "created_at": "2026-11-26T10:00:00.000Z",
                   "likes": 56, "likes_7d": 3, "tags": ["rl", "trl", "agents"], "categories": ["rl"],
                   "url": "https://huggingface.co/blog/training-swarms"}


# Only days inside [start_date, today - lag] are yielded; newer posts wait, older ones are outside the window.
def test_collect_lagged_window_and_marks_days_done(tmp_path, monkeypatch):
    main = [[post("/blog/too-new", "2026-11-28"), post("/blog/nvidia/in-window", "2026-11-20")],
            [post("/blog/first-day", "2026-11-01"), post("/blog/too-old", "2026-10-30")]]
    monkeypatch.setattr(hf, "_get_json", fake_api(main, []))
    recs = list(art.collect(CFG, today=TODAY, root=tmp_path))
    assert [r["id"] for r in recs] == ["article:nvidia/in-window", "article:first-day"]
    done = art.load_done(tmp_path)
    assert min(done) == "2026-11-01" and max(done) == "2026-11-23" and len(done) == 23  # empty days are done too


# Paging stops at the first page that is entirely older than the oldest day still needed.
def test_paging_stops_when_page_is_older_than_window(tmp_path, monkeypatch):
    calls = []
    main = [[post("/blog/a", "2026-11-20")], [post("/blog/b", "2026-10-15")], [post("/blog/c", "2026-10-01")]]
    monkeypatch.setattr(hf, "_get_json", fake_api(main, [], calls))
    list(art.collect({**CFG, "community": {"enabled": False}}, today=TODAY, root=tmp_path))
    assert [c[1]["p"] for c in calls] == [0, 1]  # page 2 is never requested


# Second run: nothing new until a day turns 7 days old, then only that day (and no request when nothing is due).
def test_collect_is_incremental(tmp_path, monkeypatch):
    calls = []
    main = [[post("/blog/new-day", "2026-11-24"), post("/blog/old-day", "2026-11-20")]]
    monkeypatch.setattr(hf, "_get_json", fake_api(main, [], calls))
    assert [r["id"] for r in art.collect(CFG, today=TODAY, root=tmp_path)] == ["article:old-day"]
    calls.clear()
    assert list(art.collect(CFG, today=TODAY, root=tmp_path)) == [] and calls == []
    assert [r["id"] for r in art.collect(CFG, today=date(2026, 12, 1), root=tmp_path)] == ["article:new-day"]


# Filters: partnerships posts are dropped, community posts need min_upvotes, a post in both lists counts as main.
def test_filters_and_cross_section_dedup(tmp_path, monkeypatch):
    main = [[post("/blog/ad", "2026-11-20", tags=["guide", "Partnerships"], canonical=True),
             post("/blog/ibm-granite/both", "2026-11-19")]]
    community = [[post("/blog/ibm-granite/both", "2026-11-19"),
                  post("/blog/user/spam", "2026-11-18", upvotes=1, name="user", kind="user"),
                  post("/blog/user/good", "2026-11-18", upvotes=4, name="user", kind="user")]]
    monkeypatch.setattr(hf, "_get_json", fake_api(main, community))
    recs = list(art.collect(CFG, today=TODAY, root=tmp_path))
    assert [(r["id"], r["section"]) for r in recs] == [("article:ibm-granite/both", "main"),
                                                       ("article:user/good", "community")]


# community.enabled: false -> the community list is never requested.
def test_community_can_be_switched_off(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(hf, "_get_json", fake_api([[post("/blog/a", "2026-11-20")]], [[]], calls))
    list(art.collect({**CFG, "community": {"enabled": False}}, today=TODAY, root=tmp_path))
    assert all(not path.endswith("/community") for path, _ in calls)


# A failure while paging leaves the state untouched, so the next run collects the same days again.
def test_failure_marks_nothing_done(tmp_path, monkeypatch):
    def broken(path, params=None):
        if path.endswith("/community"):
            raise hf.HfApiError("HF down")
        return {"allBlogs": [post("/blog/a", "2026-11-20")] if params["p"] == 0 else [], "pageIndex": params["p"]}
    monkeypatch.setattr(hf, "_get_json", broken)
    got = []
    with pytest.raises(hf.HfApiError):
        for r in art.collect(CFG, today=TODAY, root=tmp_path):
            got.append(r["id"])
    assert got == ["article:a"] and art.load_done(tmp_path) == set()


# If the API ignored the page parameter the loop would never end: a wrong pageIndex is an error instead.
def test_wrong_page_index_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(hf, "_get_json", lambda path, params=None: {"allBlogs": [post("/blog/a", "2026-11-20")],
                                                                    "pageIndex": 0})
    with pytest.raises(hf.HfApiError, match="pageIndex"):
        list(art.collect({**CFG, "community": {"enabled": False}}, today=TODAY, root=tmp_path))


# No limit per author by default (that belongs in trends, per topic). With community.max_per_author_per_day = 2
# only an author's 2 most upvoted community posts of a day are kept; other days, other authors and the main
# section are not affected.
def test_community_author_day_cap(tmp_path, monkeypatch):
    main = [[post(f"/blog/org/main-{i}", "2026-11-20", name="org") for i in range(3)]]
    community = [[post("/blog/hack/a", "2026-11-18", upvotes=3, name="hack"),
                  post("/blog/hack/b", "2026-11-18", upvotes=9, name="hack"),
                  post("/blog/hack/c", "2026-11-18", upvotes=5, name="hack"),
                  post("/blog/hack/d", "2026-11-17", upvotes=2, name="hack"),
                  post("/blog/other/e", "2026-11-18", upvotes=2, name="other")]]
    monkeypatch.setattr(hf, "_get_json", fake_api(main, community))
    assert len(list(art.collect(CFG, today=TODAY, root=tmp_path / "default"))) == 8  # default: nothing capped
    capped = {**CFG, "community": {**CFG["community"], "max_per_author_per_day": 2}}
    ids = [r["id"] for r in art.collect(capped, today=TODAY, root=tmp_path)]
    assert ids == ["article:org/main-0", "article:org/main-1", "article:org/main-2",
                   "article:hack/b", "article:hack/c", "article:hack/d", "article:other/e"]
    # 0 switches the limit off
    rows = [art.article_row(p, "community") for p in community[0]]
    assert len(art.cap_per_author_day(rows, 0)) == 5 and len(art.cap_per_author_day(rows, 1)) == 3


PAGE = """<html><body><nav><p>Site menu</p></nav>
<div class="blog-content prose mx-auto">
  <div class="mb-4"><a href="/blog">Back to Articles</a></div>
  <h1><span>The title</span></h1>
  <div><div>Published November 18, 2026</div><a class="btn">Update on GitHub</a></div>
  <div class="not-prose"><div data-target="UpvoteControl"><button>Upvote 45</button></div></div>
  <div class="relative">
    <div class="contents" data-target="SideNavigation"><div><ul><li>Why it works</li></ul></div></div>
    <p><em>Streaming experts</em> from SSD gets within 6&#37; of the baseline.</p>
    <h2><a href="#x"></a><span>Why it works</span></h2>
    <p>Only the hot experts stay in <code>RAM</code>.</p>
    <pre><code>import torch  # code is left out</code></pre>
    <ul><li>first point</li><li>second point<ul><li>nested point</li></ul></li></ul>
    <div><div>a nested div must not end the block early</div></div>
    <blockquote><p>Quoted text.</p></blockquote>
  </div>
</div>
<footer><p>Footer text</p></footer></body></html>"""


# Only paragraphs, headings, list items and quotes inside blog-content: no menu, title, date, button, table of
# contents, code or footer.
def test_extract_body():
    body = art.extract_body(PAGE)
    assert body.split("\n") == ["Streaming experts from SSD gets within 6% of the baseline.", "Why it works",
                                "Only the hot experts stay in RAM.", "first point", "second point nested point",
                                "Quoted text."]
    assert art.extract_body(PAGE, max_chars=20) == body[:20]
    assert art.extract_body("<html><body><p>no article block</p></body></html>") == ""


# fetch_body: one page request per kept article (not for filtered ones); a failed page leaves text empty.
def test_collect_fetches_bodies(tmp_path, monkeypatch):
    main = [[post("/blog/a", "2026-11-20"), post("/blog/broken", "2026-11-19")]]
    community = [[post("/blog/u/kept", "2026-11-18", upvotes=4), post("/blog/u/zero", "2026-11-18", upvotes=0)]]
    monkeypatch.setattr(hf, "_get_json", fake_api(main, community))
    asked = []

    def page(url):
        asked.append(url.rsplit("/blog/", 1)[1])
        if url.endswith("/broken"):
            raise hf.HfApiError("HTTP 404")
        return PAGE

    monkeypatch.setattr(art, "_get_text", page)
    cfg = {**CFG, "fetch_body": True, "body_delay_seconds": 0}
    recs = {r["id"]: r["text"] for r in art.collect(cfg, today=TODAY, root=tmp_path)}
    assert asked == ["a", "broken", "u/kept"]
    assert recs["article:a"].startswith("Streaming experts") and recs["article:broken"] == ""
    assert recs["article:u/kept"].endswith("Quoted text.") and len(art.load_done(tmp_path)) == 23


# An outage (many pages in a row fail) stops the run and marks no day done, instead of storing empty articles.
def test_body_outage_stops_the_run(tmp_path, monkeypatch):
    main = [[post(f"/blog/p{i}", "2026-11-20") for i in range(6)]]
    monkeypatch.setattr(hf, "_get_json", fake_api(main, []))

    def down(url):
        raise hf.HfApiError("HTTP 503")

    monkeypatch.setattr(art, "_get_text", down)
    cfg = {**CFG, "fetch_body": True, "body_delay_seconds": 0, "max_consecutive_body_failures": 3}
    with pytest.raises(hf.HfApiError, match="in a row"):
        list(art.collect(cfg, today=TODAY, root=tmp_path))
    assert art.load_done(tmp_path) == set()


# The organisation's plan and follower count are kept (users have neither): preprocessing uses the plan to tell
# organisations with a paid plan from other accounts.
def test_article_row_keeps_the_organisation_plan():
    org = art.article_row(post("/blog/nvidia/autofa", "2026-11-30", plan="plus"), "main")
    assert org["author_plan"] == "plus" and org["author_followers"] == 1200 and org["author_type"] == "org"
    free = art.article_row(post("/blog/some-lab/x", "2026-11-30", name="some-lab", plan=None), "community")
    assert free["author_plan"] is None and free["author_type"] == "org"
    item = post("/blog/ibm/x", "2026-11-30", name="ibm", plan=None)
    item["orgPlan"] = "enterprise"  # the main list repeats the plan next to the post
    assert art.article_row(item, "main")["author_plan"] == "enterprise"

