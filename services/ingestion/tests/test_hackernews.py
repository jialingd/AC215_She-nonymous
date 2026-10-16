"""Pure helpers of the Hacker News collector (no network)."""
from datetime import date

from ingestion.sources.hackernews import (DEFAULT_DOMAINS, arxiv_ids_in, is_ai_paper, research_links,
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
