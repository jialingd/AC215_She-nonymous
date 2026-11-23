// Pure helpers shared by the screens (no React): unit-tested in format.test.js.

// Research areas: keyword rules on a topic's label + keywords (dashboard filter and researcher persona).
export const AREAS = {
  all: [],
  llm: ["llm", "language", "reasoning", "decoding", "token", "moe", "expert", "diffusion text", "inference", "agent"],
  vision: ["vision", "vit", "image", "segmentation", "dino", "patch", "vlm", "ocr"],
  multimodal: ["multimodal", "vlm", "visionlanguage", "vision-language", "phone", "image"],
  rl: ["rl", "reward", "policy", "robot", "reinforcement", "ppo", "locomotion"],
  systems: ["mamba", "state space", "inference", "quantized", "latency", "edge", "parallelism", "gpu"],
};

export const inArea = (t, area) =>
  area === "all" || (AREAS[area] || []).some((k) => `${t.label} ${(t.keywords || []).join(" ")}`.toLowerCase().includes(k));

// growth_wow from the API is a relative change (0.25 = +25 %)
export const pct = (x) => `${x >= 0 ? "+" : ""}${Math.round(100 * x)}%`;

// Long histories (3 years = 1,100+ days) are binned by week: one bar per day would be narrower than a pixel,
// and weekly bins also hide arXiv's weekday cycle.
export function binDaily(daily, maxBars = 180) {
  if (daily.length <= maxBars) return { bins: daily, unit: "daily" };
  const bins = [];
  for (let i = 0; i < daily.length; i += 7) {
    const wk = daily.slice(i, i + 7);
    const sum = (k) => wk.reduce((a, d) => a + (d[k] || 0), 0);
    bins.push({ day: wk[0].day, posts: sum("posts"), hn: sum("hn"), hf: sum("hf"), arxiv: sum("arxiv") });
  }
  return { bins, unit: "weekly" };
}

// Evidence papers (rag chunks) carry a title. Conference papers only have a year: the rag stage stores
// <year>-01-01 as the day, so that placeholder date is hidden. Social posts (created_at) show their date.
export const isPaper = (p) => Boolean(p.title) && p.created_at == null && (p.platform === "conference" || p.platform === "arxiv");
const yearOnly = (p) => isPaper(p) && /^\d{4}-01-01$/.test(p.day || "");
export const postDate = (p) => (yearOnly(p) ? "" : (p.created_at || p.day || "").slice(0, 10));
export function postText(p) {
  let t = String(p.text ?? "");
  // chunk 0 is "<title>. <abstract>": drop the title there, it is shown above; later chunks start mid-abstract
  if (isPaper(p) && t.startsWith(`${p.title}. `)) t = t.slice(p.title.length + 2);
  return (isPaper(p) && p.chunk_index > 0 ? "… " : "") + t;
}

// Related topics: why each one is related (trends/related.py via the api).
export const REASON = {
  similar_meaning: () => "similar meaning",
  moves_together: () => "rises & falls together",
  leads: (r) => `this topic moves ~${r.lag_days}d earlier`,
  follows: (r) => `moves ~${-r.lag_days}d after it`,
  shared_keywords: () => "shared keywords",
};
export const reasonText = (key, r) => (REASON[key] || (() => key))(r);

// Post search: headline sentence for the weekly curve (/api/posts/search -> summary).
export function trendSentence(res) {
  const s = res.summary;
  if (!s || !s.mentions) return `No posts mention “${res.query}”.`;
  const base = `${s.mentions.toLocaleString("en-US")} matching posts, peak ${s.peak_mentions} in the week of ${s.peak_week}.`;
  const r = s.recent_vs_prior_share;
  if (r == null) return base;
  const dir = r >= 1.15 ? "rising" : r <= 0.87 ? "falling" : "flat";
  return `${base} Share of all posts in the last ${s.window_weeks} weeks vs the ${s.window_weeks} before: ×${r.toFixed(2)} (${dir}).`;
}

// Recharts series for the weekly curve: share as % (2 decimals) or raw counts per platform.
export const toChartRows = (weekly) =>
  weekly.map((w) => ({ ...w, sharePct: Math.round(w.share * 10000) / 100 }));
