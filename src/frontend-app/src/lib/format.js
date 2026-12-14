// Pure helpers shared by the screens (no React): unit-tested in format.test.js.

// Research areas: keyword rules on a topic's label + keywords (dashboard filter and researcher persona).
// A keyword matches whole words only, so "rl" no longer finds "world" and "edge" no longer finds "knowledge":
//   short keywords (up to 4 letters: rl, vit, ocr, edge)  the word itself, or its plural ("llms")
//   longer keywords                                        the start of a word ("agent" finds "agents", "agentic")
export const AREAS = {
  all: [],
  llm: ["llm", "language", "reasoning", "decoding", "token", "moe", "expert", "diffusion text", "inference", "agent"],
  vision: ["vision", "vit", "image", "segmentation", "dino", "dinov2", "dinov3", "patch", "vlm", "ocr"],
  multimodal: ["multimodal", "vlm", "visionlanguage", "vision-language", "phone", "image"],
  rl: ["rl", "reward", "policy", "robot", "reinforcement", "ppo", "locomotion"],
  systems: ["mamba", "state space", "inference", "quantized", "latency", "edge", "parallelism", "gpu"],
};

const SHORT = 4;
const escapeRe = (k) => k.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const keywordRe = (k) => new RegExp(`(^|[^a-z0-9])${escapeRe(k)}${k.length <= SHORT ? "s?($|[^a-z0-9])" : ""}`);
const AREA_RES = Object.fromEntries(Object.entries(AREAS).map(([area, words]) => [area, words.map(keywordRe)]));

export const inArea = (t, area) => {
  if (area === "all") return true;
  const text = `${t.label} ${(t.keywords || []).join(" ")}`.toLowerCase();
  return (AREA_RES[area] || []).some((re) => re.test(text));
};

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

// Where a post or paper comes from, as a reader would say it ("Hacker News", not the warehouse codes "hn · hackernews").
const SOURCES = { hn: "Hacker News", hf: "Hugging Face", hf_article: "Hugging Face", arxiv: "arXiv" };
const HF_KIND = { "hf/paper": "Daily Papers", "hf/blog": "blog", "hf/org": "organisation article",
  "hf/community": "community article", "hf/model": "model", "hf/dataset": "dataset" };
export function sourceLabel(p) {
  const name = SOURCES[p.platform];
  if (!name) return [p.platform, p.community].filter(Boolean).join(" · ");
  if (p.platform === "hn") return name;
  if (p.platform === "arxiv") return [name, p.community].filter(Boolean).join(" · ");
  return [name, HF_KIND[p.community]].filter(Boolean).join(" · ");
}

// A social post as the page shows it. The warehouse text of a Hacker News story is "title + Ask/Show text + the
// linked urls" in one line, so printed as is it reads "Nvidia agrees to … https://www.theinformation.com/articles/…
// ?utm campaign=article email&utm content=… https://techcrunch.com/…". This splits it into
//   headline  the title; for a card without one (stored before the api sent titles) the start of the text
//             without the links, cut at HEADLINE_MAX characters so a long Ask HN text is never one big link
//   body      the rest of the text of a paper post (its abstract, "…" when the card cut it), else "". The text an
//             author adds to an Ask / Show HN story is not shown: the card holds only its first 400 characters,
//             and the headline already links to the full post.
//   links     [{ href, host }] of the linked pages, one per site, at most 3
//   href      where the headline points: the first linked page, else the post itself
// Text cleaning upstream turns "_" into a space, which cuts tracking parameters off a url ("?utm campaign=…"):
// such leftovers after a link are dropped, and so is a link cut off by the 400-character limit of the card.
const host = (u) => {
  try {
    return new URL(u).hostname.replace(/^www\./, "");
  } catch {
    return "";
  }
};
const HEADLINE_MAX = 120;
const cut = (s, n) => (s.length > n ? `${s.slice(0, n).replace(/\s+\S*$/, "")}…` : s);
export function postParts(p) {
  const raw = String(p.text ?? "").trim();
  const tokens = raw ? raw.split(/\s+/) : [];
  const cutOff = raw.length >= 400; // post_card() cuts the text there: the last link may be incomplete
  const words = [];
  const links = [];
  let afterLink = false;
  tokens.forEach((tok, i) => {
    const m = tok.match(/^(.*?)(https?:\/\/\S+)$/);
    if (m) {
      if (m[1].replace(/[([]/g, "")) words.push(m[1]);
      afterLink = true;
      const href = m[2].replace(/[)\].,;]+$/, "").replace(/[?&][^=&]*$/, "");
      const h = host(href);
      if (h && !(cutOff && i === tokens.length - 1) && !links.some((l) => l.host === h)) links.push({ href, host: h });
    } else if (!(afterLink && /[=&]/.test(tok))) {
      words.push(tok);
    }
  });
  const text = words.join(" ").trim();
  const title = !isPaper(p) && p.title ? String(p.title).trim() : "";
  let body = "";
  if (title && p.platform === "arxiv") {
    body = (text.toLowerCase().startsWith(title.toLowerCase()) ? text.slice(title.length) : text).trim();
    if (body && cutOff) body += "…";
  }
  return { headline: title || cut(text, HEADLINE_MAX), body, links: links.slice(0, 3), href: links[0]?.href || p.url || "" };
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

// "3 hours ago" for the moment a list was made (ISO timestamp), so that a reader sees at once how fresh it is.
// Empty when the timestamp is missing or unreadable: the caller then falls back to a plain date.
export function ago(iso, now = Date.now()) {
  const t = Date.parse(iso);
  if (!iso || Number.isNaN(t)) return "";
  const hours = Math.floor(Math.max(0, now - t) / 3_600_000);
  if (hours < 1) return "less than an hour ago";
  if (hours < 24) return hours === 1 ? "1 hour ago" : `${hours} hours ago`;
  const days = Math.floor(hours / 24);
  return days === 1 ? "yesterday" : `${days} days ago`;
}
