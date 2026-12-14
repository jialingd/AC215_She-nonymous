// Frontend unit tests (Vitest): the pure helpers the screens use. `npm run test:unit` (CI: lint job).
import { describe, expect, it } from "vitest";
import {
  ago, binDaily, inArea, isPaper, pct, postDate, postParts, postText, reasonText, sourceLabel, toChartRows, trendSentence,
} from "./format.js";

describe("pct", () => {
  it("formats a relative change with a sign", () => {
    expect(pct(0.25)).toBe("+25%");
    expect(pct(-0.2)).toBe("-20%");
    expect(pct(0)).toBe("+0%");
  });
});

describe("inArea", () => {
  const t = { label: "small vision language models", keywords: ["vlm", "edge"] };
  const topic = (label, keywords = []) => ({ label, keywords });
  it("matches keywords of the area in label or keywords", () => {
    expect(inArea(t, "all")).toBe(true);
    expect(inArea(t, "vision")).toBe(true);
    expect(inArea(t, "rl")).toBe(false);
    expect(inArea(t, "unknown-area")).toBe(false);
  });
  it("short keywords match whole words only", () => {
    expect(inArea(topic("world models / video"), "rl")).toBe(false);        // "rl" inside "world"
    expect(inArea(topic("knowledge graphs"), "systems")).toBe(false);       // "edge" inside "knowledge"
    expect(inArea(topic("gravity / activity"), "vision")).toBe(false);      // "vit" inside both
    expect(inArea(topic("offline rl / benchmarks"), "rl")).toBe(true);
    expect(inArea(topic("on-device", ["edge", "latency"]), "systems")).toBe(true);
    expect(inArea(topic("small llms"), "llm")).toBe(true);                   // plural
    expect(inArea(topic("self-supervised", ["dinov2"]), "vision")).toBe(true);
  });
  it("longer keywords match the start of a word", () => {
    expect(inArea(topic("agentic workflows"), "llm")).toBe(true);           // agent -> agentic
    expect(inArea(topic("robotics / manipulation"), "rl")).toBe(true);      // robot -> robotics
    expect(inArea(topic("tokenizers"), "llm")).toBe(true);
    expect(inArea(topic("dispatch systems"), "vision")).toBe(false);        // "patch" inside "dispatch"
    expect(inArea(topic("microphone arrays"), "multimodal")).toBe(false);   // "phone" inside "microphone"
    expect(inArea(topic("vision-language-action"), "multimodal")).toBe(true);
    expect(inArea(topic("state space models"), "systems")).toBe(true);      // keyword with a space
  });
});

describe("binDaily", () => {
  it("keeps short series daily", () => {
    const daily = [{ day: "2026-10-01", posts: 1 }];
    expect(binDaily(daily)).toEqual({ bins: daily, unit: "daily" });
  });
  it("sums long series per 7 days", () => {
    const daily = Array.from({ length: 14 }, (_, i) => ({ day: `d${i}`, posts: 1, hn: 1, arxiv: 2, hf: 0 }));
    const { bins, unit } = binDaily(daily, 10);
    expect(unit).toBe("weekly");
    expect(bins).toEqual([
      { day: "d0", posts: 7, hn: 7, arxiv: 14, hf: 0 },
      { day: "d7", posts: 7, hn: 7, arxiv: 14, hf: 0 },
    ]);
  });
});

describe("papers vs posts", () => {
  const paper = { title: "T", platform: "conference", day: "2024-01-01", text: "T. abstract", chunk_index: 0 };
  const post = { platform: "hn", created_at: "2026-10-03T00:00:00+00:00", text: "hello" };
  it("hides the placeholder year date of a paper and strips its title", () => {
    expect(isPaper(paper)).toBe(true);
    expect(postDate(paper)).toBe("");
    expect(postText(paper)).toBe("abstract");
    expect(postText({ ...paper, chunk_index: 2, text: "mid" })).toBe("… mid");
  });
  it("shows the date of a post", () => {
    expect(isPaper(post)).toBe(false);
    expect(postDate(post)).toBe("2026-10-03");
    expect(postText(post)).toBe("hello");
  });
});

describe("sourceLabel", () => {
  it("names the source instead of the warehouse codes", () => {
    expect(sourceLabel({ platform: "hn", community: "hackernews" })).toBe("Hacker News");
    expect(sourceLabel({ platform: "arxiv", community: "cs.CL" })).toBe("arXiv · cs.CL");
    expect(sourceLabel({ platform: "hf", community: "hf/paper" })).toBe("Hugging Face · Daily Papers");
    expect(sourceLabel({ platform: "hf_article", community: "hf/org" })).toBe("Hugging Face · organisation article");
    expect(sourceLabel({ platform: "conference", community: "NeurIPS" })).toBe("conference · NeurIPS");
  });
});

describe("postParts", () => {
  const hn = { platform: "hn", created_at: "2026-08-27T00:00:00+00:00", url: "https://news.ycombinator.com/item?id=1" };
  it("splits a Hacker News story into headline and linked sites, without the leftovers of a tracking url", () => {
    const text = "Nvidia agrees to acquire Hugging Face for $13B https://www.theinformation.com/articles/nvidia-agrees"
      + "?utm campaign=article email&utm content=article-17723 (paywalled) https://techcrunch.com/2026/08/24/hf/ "
      + "https://www.businessinsider.com/nvidia-in-talks".padEnd(260, "x");
    expect(text.length).toBeGreaterThanOrEqual(400);
    const parts = postParts({ ...hn, title: "Nvidia agrees to acquire Hugging Face for $13B", text });
    expect(parts.headline).toBe("Nvidia agrees to acquire Hugging Face for $13B");
    expect(parts.body).toBe("");
    // the tracking tail is cut off the first link; the last link is dropped: the 400-character cut may have broken it
    expect(parts.links).toEqual([
      { href: "https://www.theinformation.com/articles/nvidia-agrees", host: "theinformation.com" },
      { href: "https://techcrunch.com/2026/08/24/hf/", host: "techcrunch.com" },
    ]);
    expect(parts.href).toBe("https://www.theinformation.com/articles/nvidia-agrees");
  });
  it("shows only the title of an Ask HN story: the author's text is not printed, the title links to the post", () => {
    const parts = postParts({ ...hn, title: "Ask HN: Can we please limit the AI news flood?",
      text: "Ask HN: Can we please limit the AI news flood? Over past couple months I noticed that HN feed is almost" });
    expect(parts).toEqual({ headline: "Ask HN: Can we please limit the AI news flood?", body: "", links: [], href: hn.url });
  });
  it("without a title (cards stored before the api sent one) the headline is a short start of the text", () => {
    const short = postParts({ ...hn, text: "Show HN: Q&A bot for AT&T docs https://github.com/a/b" });
    expect(short).toEqual({ headline: "Show HN: Q&A bot for AT&T docs", body: "",
      links: [{ href: "https://github.com/a/b", host: "github.com" }], href: "https://github.com/a/b" });
    const long = postParts({ ...hn, text: `Ask HN: Are you tired too in this AI era? ${"Although AI lets us do much more ".repeat(8)}` });
    expect(long.headline.length).toBeLessThanOrEqual(121);
    expect(long.headline.endsWith("…")).toBe(true);
    expect(long.body).toBe("");
  });
  it("keeps the abstract of a paper post and marks it when the card cut it", () => {
    const paper = { platform: "arxiv", created_at: "2026-10-01T00:00:00+00:00", url: "https://arxiv.org/abs/1", title: "A title" };
    expect(postParts({ ...paper, text: "A title We study things." }).body).toBe("We study things.");
    expect(postParts({ ...paper, text: `A title ${"word ".repeat(100)}`.slice(0, 400) }).body.endsWith("…")).toBe(true);
  });
});

describe("reasonText", () => {
  it("explains lead / lag and falls back to the key", () => {
    expect(reasonText("leads", { lag_days: 3 })).toBe("this topic moves ~3d earlier");
    expect(reasonText("follows", { lag_days: -4 })).toBe("moves ~4d after it");
    expect(reasonText("new_reason", {})).toBe("new_reason");
  });
});

describe("post search summary", () => {
  it("says when nothing matched", () => {
    expect(trendSentence({ query: "x", summary: { mentions: 0 } })).toBe("No posts mention “x”.");
  });
  it("reports peak and direction", () => {
    const s = trendSentence({ query: "x", summary: { mentions: 1200, peak_mentions: 40, peak_week: "2026-05-04",
      recent_vs_prior_share: 1.5, window_weeks: 12 } });
    expect(s).toContain("1,200 matching posts");
    expect(s).toContain("×1.50 (rising)");
  });
  it("omits the direction without enough history", () => {
    expect(trendSentence({ query: "x", summary: { mentions: 2, peak_mentions: 2, peak_week: "w", recent_vs_prior_share: null } }))
      .toBe("2 matching posts, peak 2 in the week of w.");
  });
  it("converts share to percent for the chart", () => {
    expect(toChartRows([{ week: "w", share: 0.012345 }])[0].sharePct).toBe(1.23);
  });
});

// The hot list says how long ago it was made, in words a visitor reads at a glance.
describe("ago", () => {
  const now = Date.parse("2026-12-14T15:00:00Z");
  it("counts whole hours, then days", () => {
    expect(ago("2026-12-14T14:20:00Z", now)).toBe("less than an hour ago");
    expect(ago("2026-12-14T13:59:00Z", now)).toBe("1 hour ago");
    expect(ago("2026-12-14T04:20:33.184729+00:00", now)).toBe("10 hours ago"); // the api's own timestamp format
    expect(ago("2026-12-13T15:00:00Z", now)).toBe("yesterday");
    expect(ago("2026-12-11T09:00:00Z", now)).toBe("3 days ago");
  });
  it("a clock that is a little behind the server does not give a negative time", () => {
    expect(ago("2026-12-14T15:00:20Z", now)).toBe("less than an hour ago");
  });
  it("is empty without a readable timestamp", () => {
    for (const bad of [undefined, null, "", "not a date"]) expect(ago(bad, now)).toBe("");
  });
});
