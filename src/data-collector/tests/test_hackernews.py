# Tests the pure helpers of ingestion.sources.hackernews (Hacker News collector + AI/ML filter).
# No network and no model download: only functions that take plain values are called (no Algolia/arXiv
# requests, no fastembed SemanticScorer), so nothing has to be faked.
# Table-style cases use @pytest.mark.parametrize: each row is its own test, so a failure names the exact input.
# Run only this file: just test -k test_hackernews   (no Docker: just test-local -k test_hackernews)
"""Pure helpers of the Hacker News collector (no network, no model download)."""
from datetime import date

import pytest

from ingestion.sources.hackernews import (DEFAULT_AI_DOMAINS, DEFAULT_AI_TERMS, DEFAULT_AI_TLDS, RESEARCH_DOMAINS,
                                          add_day_rank, ai_check, apply_tiers, arxiv_ids_in, compile_terms,
                                          day_blocks, has_ai_term, host_in, host_of, is_ai_host, is_ai_paper,
                                          link_type, percentile_ranks, research_links, sampled, story_urls,
                                          target_days, tier_of, url_words, window)

PAT = compile_terms(DEFAULT_AI_TERMS)


CFG = {"start_date": "2023-09-01", "window_end_days_ago": 30}


# First run backfills from start_date up to 30 days ago; later nights fetch only the day that just turned 30 days old.
def test_target_days_lagged_window_and_incremental():
    first_run = target_days(*window(CFG, date(2026, 10, 15)), set())
    assert first_run[0] == date(2023, 9, 1) and first_run[-1] == date(2026, 9, 15)
    assert len(first_run) == (date(2026, 9, 15) - date(2023, 9, 1)).days + 1
    done = {d.isoformat() for d in first_run}
    # next night only the day that just turned 30 days old is fetched
    assert target_days(*window(CFG, date(2026, 10, 16)), done) == [date(2026, 9, 16)]


# The window starts on the fixed start_date (str or YAML date), not on a rolling "today - N days".
@pytest.mark.parametrize("start", ["2023-09-01", date(2023, 9, 1)])
def test_window_uses_fixed_start_date(start):
    assert window({"start_date": start, "window_end_days_ago": 30}, date(2026, 10, 15)) == (
        date(2023, 9, 1), date(2026, 9, 15))
    # the start does not move as time passes (the old 1095-day window did)
    assert window({"start_date": start}, date(2027, 3, 1))[0] == date(2023, 9, 1)


# Without start_date the legacy rolling window is still understood (old configs keep working).
def test_window_legacy_rolling_start():
    assert window({"window_start_days_ago": 1095, "window_end_days_ago": 30}, date(2026, 10, 15)) == (
        date(2023, 10, 16), date(2026, 9, 15))


# Switching from the old rolling window: only the gap before it (2023-09-01 .. 2023-10-16) is fetched,
# the days the old window already collected stay done.
def test_start_date_backfills_only_the_gap():
    today = date(2026, 10, 15)
    old_done = {d.isoformat() for d in target_days(*window({"window_start_days_ago": 1095}, today), set())}
    gap = target_days(*window(CFG, today), old_done)
    assert gap[0] == date(2023, 9, 1) and gap[-1] == date(2023, 10, 15) and len(gap) == 45


# Days are grouped into runs of consecutive dates (max 7) so each API request covers one time range.
def test_day_blocks():
    days = target_days(*window(CFG, date(2026, 10, 15)), set())
    blocks = day_blocks(days, 7)
    assert all(len(b) <= 7 for b in blocks) and sum(map(len, blocks)) == len(days)
    assert day_blocks([date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 4)], 7) == [
        [date(2026, 1, 1), date(2026, 1, 2)], [date(2026, 1, 4)]]


# Host matching uses whole domains (subdomains yes, look-alikes no).
@pytest.mark.parametrize("host, expected", [
    ("blog.openai.com", "openai.com"),   # subdomain of a known AI lab
    ("openai.com", "openai.com"),
    ("notopenai.com", None),             # look-alike, not a subdomain
])
def test_host_in(host, expected):
    assert host_in(host, DEFAULT_AI_DOMAINS) == expected


# arXiv ids are found in HTML-escaped story text; look-alike research hosts are not research links.
def test_hosts_and_research_links():
    assert host_of("https://www.Anthropic.com/news/x") == "anthropic.com"
    urls = ["https://arxiv.org/abs/2510.01234", "https://notarxiv.org.example.com/x"]
    assert research_links(urls, RESEARCH_DOMAINS) == ["arxiv.org"]
    hit = {"url": None, "story_text": "Paper: <a href=\"https:&#x2F;&#x2F;arxiv.org&#x2F;abs&#x2F;2509.11877\">x</a>"}
    assert arxiv_ids_in(story_urls(hit)) == ["2509.11877"]


# Each story link is classified as research / github / ai_org / social / web, or text when there is no URL.
@pytest.mark.parametrize("url, expected", [
    ("https://arxiv.org/abs/1", "research"),
    ("https://spectrum.ieee.org/x", "research"),
    ("https://aclanthology.org/2025.acl-long.1", "research"),
    ("https://github.com/ggml-org/llama.cpp", "github"),
    ("https://openai.com/index/x", "ai_org"),
    ("https://meta.ai/muse", "ai_org"),            # .ai TLD counts as an AI organisation
    ("https://x.com/someone/status/1", "social"),
    ("https://www.nytimes.com/2026/ai.html", "web"),
    ("", "text"),
])
def test_link_type(url, expected):
    assert link_type(url, RESEARCH_DOMAINS, DEFAULT_AI_DOMAINS) == expected


# AI keywords match whole words only, in the title or the link path. Regression rows: titles the list used to miss.
@pytest.mark.parametrize("title, expected", [
    ("Show HN: an AI that reads papers", True),
    ("Running Llama 3 on a Raspberry Pi", True),
    ("New paper: diffusion models for text", True),
    ("Krea 3 - An image model built for editing at scale", True),
    ("LFM2.5-24B-A2B: Built for fast on-device agents", True),
    ("Steam Client is now faster than Epic's new vibe coded launcher", True),
    ("Email said the brain is plastic", False),        # 'ai' inside 'said' / 'email' is not a match
    ("The Gemini protocol, five years later", False),  # Gemini the protocol, not the model
    ("I finally grok monads", False),                  # 'grok' the verb
])
def test_has_ai_term_whole_words(title, expected):
    assert bool(has_ai_term(title, PAT)) is expected


def test_keyword_in_link_path_counts():
    # a GitHub repo name with no AI word in the title
    assert has_ai_term("Show HN: fast local inference " + url_words("https://github.com/vllm-project/vllm"), PAT)


# Order of the AI/ML filter rules (first matching rule wins); a story with arXiv links is kept as 'unverified'
# if the category lookup failed (cats=None).
@pytest.mark.parametrize("domain_hit, arxiv_ids, cats, keyword_hit, score, expected", [
    (True, [], {}, False, None, "domain"),
    (False, ["1"], {"1": ["cs.LG"]}, False, None, "arxiv_category"),
    (False, ["1"], {"1": ["astro-ph"]}, True, None, "keyword"),
    (False, [], {}, False, 0.6, "semantic"),        # above the 0.45 threshold
    (False, [], {}, False, 0.2, None),              # below the threshold -> rejected
    (False, ["1"], {"1": ["astro-ph"]}, False, 0.1, None),
    (False, ["1"], None, False, None, "unverified"),
], ids=["domain", "arxiv_category", "keyword", "semantic", "below_threshold", "non_ai_paper", "unverified"])
def test_ai_check_rules(domain_hit, arxiv_ids, cats, keyword_hit, score, expected):
    got = ai_check(domain_hit=domain_hit, arxiv_ids=arxiv_ids, cats=cats, keyword_hit=keyword_hit, score=score,
                   allowed=["cs.LG"], threshold=0.45)
    assert got == expected


@pytest.mark.parametrize("cats, expected", [(["cs.CL"], True), (["math.AG"], False)])
def test_is_ai_paper(cats, expected):
    assert is_ai_paper(cats, ["cs.CL"]) is expected


# Stories are ranked by points within their own UTC day.
def test_day_rank():
    stories = [{"_day": "d1", "points": 15}, {"_day": "d1", "points": 50}, {"_day": "d2", "points": 11}]
    add_day_rank(stories)
    assert [s["_rank"] for s in stories] == [2, 1, 1]


# .ai hosts count as AI organisations; other TLDs only if the domain is listed.
@pytest.mark.parametrize("host, expected", [
    ("meta.ai", True), ("liquid.ai", True), ("krea.ai", True), ("mistral.ai", True),
    ("goodfire.com", False), ("domain.example", False),
])
def test_is_ai_host(host, expected):
    assert bool(is_ai_host(host, DEFAULT_AI_DOMAINS, DEFAULT_AI_TLDS)) is expected


# Popularity tiers by day-relative percentile: top 5 % high, 75th-95th mid, the rest low.
@pytest.mark.parametrize("pct, expected", [(0.97, "high"), (0.95, "high"), (0.8, "mid"), (0.1, "low")])
def test_tier_of(pct, expected):
    assert tier_of(pct, 0.95, 0.75) == expected


# Day-relative popularity tiers keep high+mid stories and a reproducible 20% sample of low ones weighted 1/rate.
def test_day_relative_tiers_and_deterministic_sampling():
    assert percentile_ranks([1, 5, 5, 100]) == [0.0, 0.25, 0.25, 0.75]
    assert sampled("123", 0.2) == sampled("123", 0.2)  # same draw on every re-run
    share = sum(sampled(str(i), 0.2) for i in range(5000)) / 5000
    assert 0.17 < share < 0.23
    t0 = 1789344000  # one UTC day, 100 stories with 1..100 points
    hits = [{"objectID": str(i), "created_at_i": t0 + i, "points": i + 1} for i in range(100)]
    kept = apply_tiers(hits, 0.95, 0.75, 0.2)
    tiers = {h["_tier"] for h in kept}
    assert sum(h["_tier"] == "high" for h in kept) == 5 and sum(h["_tier"] == "mid" for h in kept) == 20
    assert all(h["_w"] == 5.0 for h in kept if h["_tier"] == "low") and tiers <= {"high", "mid", "low"}
    # weighted count estimates the 100 stories
    assert 70 <= sum(h["_w"] for h in kept) <= 130


# Regression: malformed links like 'http://[broken' made urlparse raise 'Invalid IPv6 URL'; they must not crash the run.
def test_broken_urls_do_not_crash():
    assert host_of("http://[broken") == ""
    assert isinstance(url_words("http://[broken"), str)
    assert research_links(["http://[::1", "https://arxiv.org/abs/2501.00001"], RESEARCH_DOMAINS) == ["arxiv.org"]
