"""Pure helpers of the Hacker News collector (no network, no model download)."""
from datetime import date

from ingestion.sources.hackernews import (DEFAULT_AI_DOMAINS, DEFAULT_AI_TERMS, DEFAULT_AI_TLDS, RESEARCH_DOMAINS,
                                          add_day_rank, ai_check, apply_tiers, arxiv_ids_in, compile_terms,
                                          day_blocks, has_ai_term, host_in, host_of, is_ai_host, is_ai_paper,
                                          link_type, percentile_ranks, research_links, sampled, story_urls,
                                          target_days, tier_of, url_words)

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


def test_ai_tld_and_research_sites():
    for host in ("meta.ai", "liquid.ai", "www.krea.ai".removeprefix("www."), "mistral.ai"):
        assert is_ai_host(host, DEFAULT_AI_DOMAINS, DEFAULT_AI_TLDS)
    assert not is_ai_host("goodfire.com", DEFAULT_AI_DOMAINS, DEFAULT_AI_TLDS)
    assert not is_ai_host("domain.example", DEFAULT_AI_DOMAINS, DEFAULT_AI_TLDS)
    assert link_type("https://meta.ai/muse", RESEARCH_DOMAINS, DEFAULT_AI_DOMAINS) == "ai_org"
    assert link_type("https://spectrum.ieee.org/x", RESEARCH_DOMAINS, DEFAULT_AI_DOMAINS) == "research"
    assert link_type("https://aclanthology.org/2025.acl-long.1", RESEARCH_DOMAINS, DEFAULT_AI_DOMAINS) == "research"


def test_new_terms_from_front_page_misses():
    assert has_ai_term("Krea 3 - An image model built for editing at scale", PAT)
    assert has_ai_term("LFM2.5-24B-A2B: Built for fast on-device agents", PAT)
    assert has_ai_term("Steam Client is now faster than Epic's new vibe coded launcher", PAT)


def test_day_relative_tiers_and_deterministic_sampling():
    assert percentile_ranks([1, 5, 5, 100]) == [0.0, 0.25, 0.25, 0.75]
    assert tier_of(0.97, 0.95, 0.75) == "high" and tier_of(0.8, 0.95, 0.75) == "mid"
    assert tier_of(0.1, 0.95, 0.75) == "low"
    assert sampled("123", 0.2) == sampled("123", 0.2)            # same draw on every re-run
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


def test_broken_urls_do_not_crash():
    assert host_of("http://[broken") == ""
    assert url_words("http://[broken/x") .strip() == "x" or isinstance(url_words("http://[broken"), str)
    assert research_links(["http://[::1", "https://arxiv.org/abs/2501.00001"], RESEARCH_DOMAINS) == ["arxiv.org"]
