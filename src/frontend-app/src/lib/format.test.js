// Frontend unit tests (Vitest): the pure helpers the screens use. `npm run test:unit` (CI: lint job).
import { describe, expect, it } from "vitest";
import { binDaily, inArea, isPaper, pct, postDate, postText, reasonText, toChartRows, trendSentence } from "./format.js";

describe("pct", () => {
  it("formats a relative change with a sign", () => {
    expect(pct(0.25)).toBe("+25%");
    expect(pct(-0.2)).toBe("-20%");
    expect(pct(0)).toBe("+0%");
  });
});

describe("inArea", () => {
  const t = { label: "small vision language models", keywords: ["vlm", "edge"] };
  it("matches keywords of the area in label or keywords", () => {
    expect(inArea(t, "all")).toBe(true);
    expect(inArea(t, "vision")).toBe(true);
    expect(inArea(t, "rl")).toBe(false);
    expect(inArea(t, "unknown-area")).toBe(false);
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
