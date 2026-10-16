"""Pure helpers of the Hacker News collector (no network, no model download)."""
from datetime import date

from ingestion.sources.hackernews import (DEFAULT_AI_DOMAINS, DEFAULT_AI_TERMS, RESEARCH_DOMAINS, add_day_rank,
                                          ai_check, arxiv_ids_in, compile_terms, day_blocks, has_ai_term,
                                          host_in, host_of, is_ai_paper, link_type, research_links, story_urls,
                                          target_days, url_words)

PAT = compile_terms(DEFAULT_AI_TERMS)


def test_target_days_lagged_window_and_incremental():
    today = date(2026, 10, 15)
    first = target_days(today, 1095, 30, set())
    assert first[-1] == date(2026, 9, 15) and len(first) == 1066
    done = {d.isoformat() for d in first}
    # next night only the day that just turned 30 days old is fetched
    assert target_days(date(2026, 10, 16), 1095, 30, done) == [date(2026, 9, 16)]


def test_day_blocks():
    days = target_days(date(2026, 10, 15), 1095, 30, set())
    blocks = day_blocks(days, 7)
    assert all(len(b) <= 7 for b in blocks) and sum(map(len, blocks)) == len(days)
    assert day_blocks([date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 4)], 7) == [
        [date(2026, 1, 1), date(2026, 1, 2)], [date(2026, 1, 4)]]


def test_hosts_and_research_links():
    assert host_of("https://www.Anthropic.com/news/x") == "anthropic.com"
    assert host_in("blog.openai.com", DEFAULT_AI_DOMAINS) == "openai.com"
    assert host_in("notopenai.com", DEFAULT_AI_DOMAINS) is None
    urls = ["https://arxiv.org/abs/2510.01234", "https://notarxiv.org.example.com/x"]
    assert research_links(urls, RESEARCH_DOMAINS) == ["arxiv.org"]
    hit = {"url": None, "story_text": "Paper: <a href=\"https:&#x2F;&#x2F;arxiv.org&#x2F;abs&#x2F;2509.11877\">x</a>"}
    assert arxiv_ids_in(story_urls(hit)) == ["2509.11877"]


def test_link_type():
    lt = lambda u: link_type(u, RESEARCH_DOMAINS, DEFAULT_AI_DOMAINS)  # noqa: E731
    assert lt("https://arxiv.org/abs/1") == "research"
    assert lt("https://github.com/ggml-org/llama.cpp") == "github"
    assert lt("https://openai.com/index/x") == "ai_org"
    assert lt("https://x.com/someone/status/1") == "social"
    assert lt("https://www.nytimes.com/2026/ai.html") == "web"
    assert lt("") == "text"


def test_keywords_whole_word_title_and_url():
    assert has_ai_term("Show HN: an AI that reads papers", PAT)
    assert has_ai_term("Running Llama 3 on a Raspberry Pi", PAT)
    assert has_ai_term("New paper: diffusion models for text", PAT)
    assert not has_ai_term("Email said the brain is plastic", PAT)
    assert not has_ai_term("The Gemini protocol, five years later", PAT)
    assert not has_ai_term("I finally grok monads", PAT)
    # the link path counts too: a GitHub repo name with no AI word in the title
    assert has_ai_term("Show HN: fast local inference " + url_words("https://github.com/vllm-project/vllm"), PAT)


def test_ai_check_rules():
    kw = dict(allowed=["cs.LG"], threshold=0.45)
    assert ai_check(domain_hit=True, arxiv_ids=[], cats={}, keyword_hit=False, score=None, **kw) == "domain"
    assert ai_check(domain_hit=False, arxiv_ids=["1"], cats={"1": ["cs.LG"]}, keyword_hit=False, score=None,
                    **kw) == "arxiv_category"
    assert ai_check(domain_hit=False, arxiv_ids=["1"], cats={"1": ["astro-ph"]}, keyword_hit=True, score=None,
                    **kw) == "keyword"
    assert ai_check(domain_hit=False, arxiv_ids=[], cats={}, keyword_hit=False, score=0.6, **kw) == "semantic"
    assert ai_check(domain_hit=False, arxiv_ids=[], cats={}, keyword_hit=False, score=0.2, **kw) is None
    assert ai_check(domain_hit=False, arxiv_ids=["1"], cats={"1": ["astro-ph"]}, keyword_hit=False, score=0.1,
                    **kw) is None
    assert ai_check(domain_hit=False, arxiv_ids=["1"], cats=None, keyword_hit=False, score=None,
                    **kw) == "unverified"
    assert is_ai_paper(["cs.CL"], ["cs.CL"]) and not is_ai_paper(["math.AG"], ["cs.CL"])


def test_day_rank():
    stories = [{"_day": "d1", "points": 15}, {"_day": "d1", "points": 50}, {"_day": "d2", "points": 11}]
    add_day_rank(stories)
    assert [s["_rank"] for s in stories] == [2, 1, 1]
