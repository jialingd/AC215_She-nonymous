// The two lists on the right of the list screens, rendered to HTML for every request state (no browser, no api).
// What a visitor sees end to end is in e2e/app.spec.mjs; here: the rules of the markup.
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { HotArticlesView, HotTopicsView } from "./HotRail.jsx";

const html = (el) => renderToStaticMarkup(el);
const count = (s, part) => s.split(part).length - 1;
const story = (i, extra = {}) => ({
  post_id: `hn:${i}`, title: `Story ${i}`, url: `https://news.ycombinator.com/item?id=${i}`, score: 100 - i, ...extra,
});
const topic = (id, extra = {}) => ({
  hot_topic_id: id, label: `topic ${id}`, hn_stories: 3, hf_articles: 0, vs_usual: 1,
  stories: [story(id * 10 + 1), story(id * 10 + 2), story(id * 10 + 3)], articles: [], ...extra,
});
const hot = (topics) => ({ asof: "2026-11-24", window_days: 7, topics });

describe("HotTopicsView", () => {
  it("shows a loading line, then an error line with the reason", () => {
    expect(html(<HotTopicsView loading />)).toContain('id="hot-loading"');
    const failed = html(<HotTopicsView error={new Error("503 no hot list")} />);
    expect(failed).toContain('id="hot-error"');
    expect(failed).toContain("503 no hot list");
    expect(failed).not.toContain('id="hot-topics"');
  });

  it("says so when the snapshot has no hot list", () => {
    const out = html(<HotTopicsView data={hot([])} />);
    expect(out).toContain('id="hot-empty"');
    expect(out).not.toContain("<ol");
  });

  it("lists the topics in the order given, numbered from 01, with the window in the subtitle", () => {
    const out = html(<HotTopicsView data={hot([topic(7), topic(3)])} />);
    expect(out).toContain("Most discussed on Hacker News, 7 days up to 2026-11-24");
    expect(count(out, 'class="rail-item"')).toBe(2);
    expect(out.indexOf("topic 7")).toBeLessThan(out.indexOf("topic 3"));
    expect(out).toContain('<span class="rail-rank">01</span>');
    expect(out).toContain('<span class="rail-rank">02</span>');
  });

  // The daily list is made every night: its subtitle says how long ago, instead of a date to work out.
  it("says how long ago the daily list was made", () => {
    const daily = { ...hot([topic(1)]), asof: "2026-12-14", fresh: true, generated_at: "2026-12-14T04:20:33+00:00" };
    const out = html(<HotTopicsView data={daily} now={Date.parse("2026-12-14T14:30:00Z")} />);
    expect(out).toContain("Most discussed on Hacker News in the last 7 days. Updated 10 hours ago.");
    expect(out).not.toContain("days up to");
  });

  it("keeps the end date for a list without a readable time of making", () => {
    const out = html(<HotTopicsView data={{ ...hot([topic(1)]), fresh: true }} />);
    expect(out).toContain("Most discussed on Hacker News, 7 days up to 2026-11-24");
  });

  it("shows two stories per topic, each a link that opens in a new tab", () => {
    const out = html(<HotTopicsView data={hot([topic(1)])} />);
    expect(count(out, 'class="rail-line"')).toBe(2);
    expect(out).toContain("Story 11");
    expect(out).toContain("Story 12");
    expect(out).not.toContain("Story 13");
    expect(out).toContain('<a href="https://news.ycombinator.com/item?id=11" target="_blank" rel="noreferrer">Story 11</a>');
    expect(out).toContain("▲89");
  });

  it("fills the two lines with Hugging Face articles when a topic has fewer stories", () => {
    const article = { post_id: "hf_article:a", title: "An article", url: "https://huggingface.co/blog/a", score: 12 };
    const out = html(<HotTopicsView data={hot([topic(1, { stories: [story(1)], articles: [article], hf_articles: 1 })])} />);
    expect(count(out, 'class="rail-line"')).toBe(2);
    expect(out).toContain("An article");
  });

  it("counts stories and articles in words, singular and plural", () => {
    expect(html(<HotTopicsView data={hot([topic(1, { hn_stories: 1 })])} />)).toContain("1 HN story");
    const both = html(<HotTopicsView data={hot([topic(1, { hn_stories: 4, hf_articles: 2 })])} />);
    expect(both).toContain("4 HN stories · 2 HF articles");
    expect(html(<HotTopicsView data={hot([topic(1, { hn_stories: 0, hf_articles: 1 })])} />)).toContain("1 HF article<");
  });

  it("marks a topic with the flame only from 3 times its usual heat", () => {
    const badge = (vs) => html(<HotTopicsView data={hot([topic(1, { vs_usual: vs })])} />);
    // the flame is its own element: it flickers when the topic is pointed at
    expect(badge(4.32)).toContain('×4 <span class="flame">🔥</span> vs usual');
    expect(badge(3)).toContain('×3 <span class="flame">🔥</span> vs usual');
    expect(badge(2.9)).not.toContain("vs usual");
    expect(badge(null)).not.toContain("vs usual");   // a topic without history has no "usual"
  });

  it("escapes post titles", () => {
    const out = html(<HotTopicsView data={hot([topic(1, { stories: [story(1, { title: "<img src=x onerror=alert(1)>" })] })])} />);
    expect(out).not.toContain("<img");
    expect(out).toContain("&lt;img");
  });
});

describe("HotArticlesView", () => {
  const article = (i, extra = {}) => ({
    title: `Article ${i}`, url: `https://huggingface.co/blog/user/a${i}`, author: `user${i}`, upvotes: 50 + i,
    upvotes_7d: 10 + i, published_at: "2026-12-08T10:00:00.000Z", ...extra,
  });

  it("shows loading, error and empty states", () => {
    expect(html(<HotArticlesView loading />)).toContain('id="hf-loading"');
    expect(html(<HotArticlesView error={new Error("timeout")} />)).toContain("Hugging Face trending unavailable: timeout");
    expect(html(<HotArticlesView data={{ articles: [] }} />)).toContain('id="hf-empty"');
  });

  it("keeps Hugging Face's order and links each title", () => {
    const out = html(<HotArticlesView data={{ articles: [article(2), article(1)] }} />);
    expect(count(out, 'class="rail-item"')).toBe(2);
    expect(out.indexOf("Article 2")).toBeLessThan(out.indexOf("Article 1"));
    expect(out).toContain('<a href="https://huggingface.co/blog/user/a2" target="_blank" rel="noreferrer">Article 2</a>');
  });

  it("shows author, upvotes of the week and the day it was published", () => {
    expect(html(<HotArticlesView data={{ articles: [article(1)] }} />)).toContain("user1 · ▲11 this week · 2026-12-08");
  });

  it("falls back to total upvotes and leaves out what is missing", () => {
    const out = html(<HotArticlesView data={{ articles: [article(1, { upvotes_7d: null, author: null, published_at: null })] }} />);
    expect(out).toContain('<div class="rail-meta">▲51 this week</div>');
  });

  it("says when the list could not be refreshed", () => {
    expect(html(<HotArticlesView data={{ articles: [article(1)], stale: true }} />)).toContain("could not refresh, showing the last list");
    expect(html(<HotArticlesView data={{ articles: [article(1)] }} />)).not.toContain("could not refresh");
  });
});
