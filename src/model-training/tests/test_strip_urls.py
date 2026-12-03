# Tests topic_model.main.strip_urls: links are taken out of the documents the topic keywords are counted on.
# Pure string function: no model, no data. Run: cd src/model-training && uv run --locked --with pytest pytest -q tests
"""No urls in the c-TF-IDF documents (a url became one long word in topic labels)."""
from topic_model.main import strip_urls


# BERTopic deletes punctuation before counting words, so a url would become "httpswwwthevergecom...".
def test_links_are_removed_and_words_kept():
    text = "Websites are closing their doors to AI agents https://www.theverge.com/ai/1013195/ai-agents-blocked-web"
    assert strip_urls(text) == "Websites are closing their doors to AI agents"
    assert strip_urls("see www.example.org/x and http://a.b/c?d=1 now") == "see   and   now"
    assert strip_urls("https://only.a/link") == "" and strip_urls(None) == ""
