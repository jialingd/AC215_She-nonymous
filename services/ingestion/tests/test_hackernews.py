"""Pure helpers of the Hacker News collector (no network)."""
from datetime import date

from ingestion.sources.hackernews import (DEFAULT_DOMAINS, add_day_rank, ai_check, arxiv_ids_in, day_blocks,
                                          flatten_comments, is_ai_paper, research_links, title_is_ai,
                                          story_urls, target_days)


def test_target_days_lagged_window_and_incremental():
    today = date(2026, 10, 15)
    first = target_days(today, 60, 30, set())
    assert first[0] == date(2026, 8, 16) and first[-1] == date(2026, 9, 15) and len(first) == 31
    done = {d.isoformat() for d in first}
    # next night only the day that just entered the window is fetched
    assert target_days(date(2026, 10, 16), 60, 30, done) == [date(2026, 9, 16)]


def test_research_links_match_host_not_substring():
    urls = ["https://arxiv.org/abs/2510.01234", "https://huggingface.co/papers/2510.1",
            "https://notarxiv.org.example.com/x", "https://blog.example.com/arxiv.org"]
    assert research_links(urls, DEFAULT_DOMAINS) == ["arxiv.org", "huggingface.co"]
    assert research_links(["https://proceedings.mlr.press/v235/x.html"], DEFAULT_DOMAINS) == ["proceedings.mlr.press"]
    assert research_links(["https://www.nytimes.com/ai"], DEFAULT_DOMAINS) == []


def test_story_urls_include_links_in_ask_hn_text():
    hit = {"url": None, "story_text": "Paper: <a href=\"https:&#x2F;&#x2F;arxiv.org&#x2F;abs&#x2F;2509.11877\">link</a>"}
    urls = story_urls(hit)
    assert arxiv_ids_in(urls) == ["2509.11877"]


def test_ai_category_filter():
    assert is_ai_paper(["cs.CL", "cs.AI"], ["cs.LG", "cs.CL"])
    assert not is_ai_paper(["astro-ph.GA", "physics.data-an"], ["cs.LG", "cs.CL"])


def test_three_year_backfill_is_queried_in_week_blocks():
    days = target_days(date(2026, 10, 15), 1095, 30, set())
    assert len(days) == 1066 and days[-1] == date(2026, 9, 15)
    blocks = day_blocks(days, 7)
    assert all(len(b) <= 7 for b in blocks) and sum(map(len, blocks)) == len(days)
    # a gap (already collected day) starts a new block
    assert day_blocks([date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 4)], 7) == [
        [date(2026, 1, 1), date(2026, 1, 2)], [date(2026, 1, 4)]]


def test_title_keyword_is_whole_word():
    terms = ["ai", "llm", "language model", "neural"]
    assert title_is_ai("Show HN: an AI that reads papers", terms)
    assert title_is_ai("Scaling laws for LLM inference", terms)
    assert not title_is_ai("Email said the brain is plastic", terms)


def test_ai_check_rules():
    allowed, terms = ["cs.LG"], ["llm"]
    assert ai_check(["huggingface.co"], [], "anything", {}, allowed, terms) == "domain"
    assert ai_check(["arxiv.org"], ["1"], "Galaxy survey", {"1": ["cs.LG"]}, allowed, terms) == "arxiv_category"
    assert ai_check(["arxiv.org"], ["1"], "LLM for galaxies", {"1": ["astro-ph"]}, allowed, terms) == "title_keyword"
    assert ai_check(["arxiv.org"], ["1"], "Galaxy survey", {"1": ["astro-ph"]}, allowed, terms) is None
    assert ai_check(["arxiv.org"], ["1"], "Galaxy survey", None, allowed, terms) == "unverified"


def test_day_rank_and_comment_tree():
    stories = [{"_day": "d1", "points": 5}, {"_day": "d1", "points": 50}, {"_day": "d2", "points": 1}]
    add_day_rank(stories)
    assert [s["_rank"] for s in stories] == [2, 1, 1]
    tree = {"children": [{"type": "comment", "text": "a", "children": [{"type": "comment", "text": "b"}]},
                         {"type": "comment", "text": None}, {"type": "comment", "text": "c"}]}
    assert [c["text"] for c in flatten_comments(tree, 10)] == ["a", "b", "c"]
    assert len(flatten_comments(tree, 2)) == 2
