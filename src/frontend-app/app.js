// ResearchPulse MS2 app skeleton: 3 screens from the MS1 mock-up, wired to the FastAPI backend.
//   #/            Screen 1 - Emerging Research Trends dashboard
//   #/topic/:id   Screen 2 - Topic detail
//   #/researcher  Screen 3 - Researcher view (persona re-ranking + watchlist, placeholder logic)
//   #/search      RAG evidence search (retrieval demo)
const API = window.RP_API || "";  // same origin; nginx proxies /api -> api container
const $app = document.getElementById("app");

// Research areas: keyword rules for now; MS3 replaces this with an embedding-based classifier.
const AREAS = {
  all: [],
  llm: ["llm", "language", "reasoning", "decoding", "token", "moe", "expert", "diffusion text", "inference", "agent"],
  vision: ["vision", "vit", "image", "segmentation", "dino", "patch", "vlm", "ocr"],
  multimodal: ["multimodal", "vlm", "visionlanguage", "vision-language", "phone", "image"],
  rl: ["rl", "reward", "policy", "robot", "reinforcement", "ppo", "locomotion"],
  systems: ["mamba", "state space", "inference", "quantized", "latency", "edge", "parallelism", "gpu"],
};
// XSS guard: every string from the API (post text, titles, keywords, labels) is scraped public content and goes
// through esc() before it is put into innerHTML. It escapes & < > " (not '), so it is safe in text and in
// double-quoted attributes; URLs are escaped but their scheme is not checked.
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
// growth_wow from the API is a relative change (0.25 = +25 %)
const pct = (x) => `${x >= 0 ? "+" : ""}${Math.round(100 * x)}%`;

// All backend calls go through here: relative /api/... URLs, which nginx proxies to the FastAPI container.
// A non-2xx answer throws "<status> <body>", which the page shows (first stop when debugging; next: the
// browser network tab and `docker compose logs api`).
async function get(path, opts) {
  const r = await fetch(API + path, opts);
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
  return r.json();
}

function spark(values, w = 140, h = 32) {
  const max = Math.max(1, ...values);
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * w},${h - (v / max) * (h - 2) - 1}`);
  return `<svg class="spark" width="${w}" height="${h}" viewBox="0 0 ${w} ${h}"><path d="M${pts.join(" L")}"/></svg>`;
}

// Long histories (3 years = 1,100+ days) are binned by week: one bar per day would be narrower than a pixel
// (the bars used to get a negative width and vanish), and weekly bins also hide arXiv's weekday cycle.
function binDaily(daily, maxBars = 180) {
  if (daily.length <= maxBars) return { bins: daily, unit: "daily" };
  const bins = [];
  for (let i = 0; i < daily.length; i += 7) {
    const wk = daily.slice(i, i + 7);
    const sum = (k) => wk.reduce((a, d) => a + (d[k] || 0), 0);
    bins.push({ day: wk[0].day, posts: sum("posts"), hn: sum("hn"), hf: sum("hf"), arxiv: sum("arxiv") });
  }
  return { bins, unit: "weekly" };
}

function barChart(daily, w = 640, h = 160) {
  const { bins, unit } = binDaily(daily);
  const max = Math.max(1, ...bins.map((d) => (d.hn || 0) + (d.hf || 0) + (d.arxiv || 0)));
  const bw = w / Math.max(bins.length, 1), bwi = Math.max(bw * 0.8, 0.5);
  const bars = bins.map((d, i) => {
    const hr = (((d.hn || 0) + (d.hf || 0)) / max) * (h - 20), hx = ((d.arxiv || 0) / max) * (h - 20);
    const tip = `${d.day}: ${d.hn || 0} HN, ${d.arxiv || 0} arXiv${d.hf ? `, ${d.hf} HF` : ""}`;
    return `<rect class="bar" x="${i * bw}" y="${h - 14 - hr}" width="${bwi}" height="${hr}"><title>${tip}</title></rect>
            <rect class="barx" x="${i * bw}" y="${h - 14 - hr - hx}" width="${bwi}" height="${hx}"><title>${tip}</title></rect>`;
  }).join("");
  const first = daily[0]?.day ?? "", last = daily.at(-1)?.day ?? "";
  return `<svg class="chart" width="100%" viewBox="0 0 ${w} ${h}">${bars}
    <text x="0" y="${h - 2}">${first}</text><text x="${w}" y="${h - 2}" text-anchor="end">${last}</text></svg>
    <div class="small muted">${unit} posts · dark = Hacker News / Hugging Face, light = arXiv papers</div>`;
}

function trendCard(t, watch) {
  // confidence = LSTM probability that the topic grows >= 1.3x in the next 7 days (the ranking model)
  const conf = t.confidence == null ? "n/a" : `${Math.round(100 * t.confidence)}%`;
  return `<div class="card">
    <h3><span class="rank">#${t.rank}</span><a href="#/topic/${t.topic_id}">${esc(t.label)}</a></h3>
    ${spark(t.sparkline_28d)}
    <div class="stats">
      <span>P(grow) <b>${conf}</b></span>
      <span>rule score <b>${t.rule_score == null ? "–" : t.rule_score.toFixed(2)}</b></span>
      <span>7d posts <b>${t.volume_7d}</b></span>
      <span class="${t.growth_wow >= 0 ? "up" : "down"}">WoW <b>${pct(t.growth_wow)}</b></span>
      <span>${t.unique_authors_7d} authors</span>
      <span>${t.cross_platform ? "multi-source ✓" : "single source"}</span>
    </div>
    <div class="chips">${t.keywords.slice(0, 6).map((k) => `<span class="chip">${esc(k)}</span>`).join("")}</div>
    ${watch ? `<div style="margin-top:10px"><button class="ghost" onclick="toggleWatch(${t.topic_id})" ${WATCH_WRITABLE ? "" : "disabled title=\"read-only on this deployment\""}>${watch.has(t.topic_id) ? "★ Watching" : "☆ Watch"}</button></div>` : ""}
  </div>`;
}

const inArea = (t, area) => area === "all" || AREAS[area].some((k) => (t.label + " " + t.keywords.join(" ")).toLowerCase().includes(k));

// ---------------------------------------------------------------- Screen 1
async function dashboard() {
  const area = sessionStorage.getItem("area") || "all";
  const data = await get("/api/trends?limit=50");
  const items = data.topics.filter((t) => inArea(t, area));
  $app.innerHTML = `
    <h1>Emerging AI/ML research trends</h1>
    <div class="muted">as of ${esc(data.asof)} · model ${esc(data.model_version)} · ranked by ${esc(data.ranked_by === "lstm" ? "LSTM P(grow)" : "rule score (LSTM not trained yet)")}
      · snapshot ${esc(data.snapshot_id)} · sources ${Object.entries(data.platforms || {}).map(([k, v]) => `${esc(k)} ${v}`).join(", ")}</div>
    <div class="filters">
      <label>Research area <select id="area">${Object.keys(AREAS).map((a) => `<option ${a === area ? "selected" : ""}>${a}</option>`).join("")}</select></label>
      <label>Forecast horizon <select disabled title="MS3: prediction model"><option>1 week</option><option>2 weeks</option></select></label>
    </div>
    <div class="grid">${items.map((t) => trendCard(t)).join("") || "<p class='muted'>No topics in this area.</p>"}</div>`;
  document.getElementById("area").onchange = (e) => { sessionStorage.setItem("area", e.target.value); dashboard(); };
}

// ---------------------------------------------------------------- Screen 2
// Evidence papers (rag chunks) carry a title. Conference papers only have a year: the rag stage stores
// <year>-01-01 as the day, so that placeholder date is hidden (the community already says e.g. "ICML 2026").
// Social posts (created_at) render as before.
const isPaper = (p) => Boolean(p.title) && p.created_at == null && (p.platform === "conference" || p.platform === "arxiv");
const yearOnly = (p) => isPaper(p) && /^\d{4}-01-01$/.test(p.day || "");
const postDate = (p) => (yearOnly(p) ? "" : (p.created_at || p.day || "").slice(0, 10));
function postText(p) {
  let t = String(p.text ?? "");
  // chunk 0 is "<title>. <abstract>": drop the title there, it is shown above; later chunks start mid-abstract
  if (isPaper(p) && t.startsWith(p.title + ". ")) t = t.slice(p.title.length + 2);
  return (isPaper(p) && p.chunk_index > 0 ? "… " : "") + t;
}
const postHtml = (p) => {
  const link = (inner) => (p.url ? `<a href="${esc(p.url)}" target="_blank">${inner}</a>` : inner);
  const title = isPaper(p) ? `<div style="margin-bottom:4px"><b>${link(esc(p.title))}</b></div>` : "";
  const meta = [esc(p.platform), esc(p.community), esc(postDate(p))].filter((x) => x).join(" · ");
  return `<div class="post">${title}<div class="meta">${meta}
${p.score == null || isPaper(p) ? "" : `· ▲${p.score}`} ${p.similarity == null ? "" : `· sim ${p.similarity}`} ${p.url ? `· <a href="${esc(p.url)}" target="_blank">source</a>` : ""}</div>${esc(postText(p))}</div>`;
};

// the list screen the topic was opened from (dashboard, researcher view or search): the back link returns there
// and the nav keeps that tab highlighted. Kept in sessionStorage so a reload of the topic page remembers it.
const LIST_SCREENS = { "#/": "all trends", "#/researcher": "researcher view", "#/search": "search evidence" };
const lastList = () => sessionStorage.getItem("lastList") || "#/";

// Related topics with the reason each one is related (trends/related.py via the api):
// similar meaning (topic embeddings), moves together / leads / follows (correlation of the daily series).
const REASON = {
  similar_meaning: () => "similar meaning",
  moves_together: () => "rises & falls together",
  leads: (r) => `this topic moves ~${r.lag_days}d earlier`,
  follows: (r) => `moves ~${-r.lag_days}d after it`,
  shared_keywords: () => "shared keywords",
};
function relatedHtml(rows) {
  if (!rows || !rows.length) return "<span class='muted'>–</span>";
  return rows.map((r) => {
    const why = (r.reasons || []).map((k) => `<span class="chip">${esc((REASON[k] || (() => k))(r))}</span>`).join("");
    const nums = [r.semantic != null ? `sim ${r.semantic.toFixed(2)}` : "", r.correlation != null ? `corr ${r.correlation.toFixed(2)}` : ""]
      .filter(Boolean).join(" · ");
    return `<div style="margin-bottom:8px"><a href="#/topic/${r.topic_id}">${esc(r.label)}</a>
      ${nums ? `<span class="muted small"> ${nums}</span>` : ""}<div class="chips">${why}</div></div>`;
  }).join("");
}

async function topicDetail(id) {
  const d = await get(`/api/topics/${id}`);
  const t = d.trend || {};
  const papers = Object.entries(d.topic.arxiv_ids || {});
  $app.innerHTML = `
    <a href="${lastList()}">← ${LIST_SCREENS[lastList()]}</a>
    <h1>${esc(d.topic.label)}</h1>
    <div class="chips">${d.topic.keywords.map((k) => `<span class="chip">${esc(k)}</span>`).join("")}</div>
    <div class="stats">
      <span>P(grow) <b>${t.confidence != null ? Math.round(100 * t.confidence) + "%" : "–"}</b></span><span>7d posts <b>${t.volume_7d ?? "–"}</b></span>
      <span>WoW <b>${t.growth_wow != null ? pct(t.growth_wow) : "–"}</b></span><span>${d.topic.size} posts total</span>
      <span>sources: ${Object.entries(d.topic.platforms).map(([k, v]) => `${k} ${v}`).join(", ")}</span>
    </div>
    <div class="two">
      <div>
        <div class="card"><h2 style="margin-top:0">Growth curve</h2>${barChart(d.daily)}</div>
        <div class="card" style="margin-top:14px"><h2 style="margin-top:0">Why is it rising?</h2>
          <div id="explain" class="muted">Retrieving evidence…</div></div>
        <div class="card" style="margin-top:14px"><h2 style="margin-top:0">Representative posts</h2>${d.representative_posts.map(postHtml).join("")}</div>
      </div>
      <div>
        <div class="card"><h2 style="margin-top:0">Linked papers</h2>
          ${papers.length ? papers.map(([a, n]) => `<div><a href="https://arxiv.org/abs/${a}" target="_blank">arXiv:${a}</a> <span class="muted small">(${n} mentions)</span></div>`).join("") : "<span class='muted'>none found</span>"}</div>
        <div class="card" style="margin-top:14px"><h2 style="margin-top:0">Communities</h2>
          ${Object.entries(d.topic.communities).map(([c, n]) => `<div>${esc(c)} <span class="muted small">${n}</span></div>`).join("")}</div>
        <div class="card" style="margin-top:14px"><h2 style="margin-top:0">Related topics</h2>
          ${relatedHtml(d.related_topics)}</div>
      </div>
    </div>`;
  try {
    // fetched after the page is rendered: /explain may wait on retrieval and Gemini, so it must not block the page
    const e = await get(`/api/topics/${id}/explain?k=4`);
    document.getElementById("explain").outerHTML =
      `<div class="explain">${esc(e.explanation)}</div><div class="small muted" style="margin:8px 0">retrieval query: “${esc(e.query)}” · LLM: ${e.llm ? esc(e.llm) : e.llm_error ? `unavailable (${esc(e.llm_error)})` : "not configured"}</div>${e.evidence.map(postHtml).join("")}`;
  } catch (err) {
    document.getElementById("explain").innerHTML = `<span class="err">explanation unavailable: ${esc(err.message)}</span>`;
  }
}

// ---------------------------------------------------------------- Screen 3
let WATCH = new Set();
let WATCH_WRITABLE = true;  // from /health: false on the public Cloud Run deployment (watchlist is read-only there)
// the watchlist is stored in the API process (in-memory), not in the browser
window.toggleWatch = async (id) => {
  if (!WATCH_WRITABLE) return;
  const r = await get(`/api/watchlist/${id}`, { method: WATCH.has(id) ? "DELETE" : "POST" });
  WATCH = new Set(r.topic_ids);
  researcher();
};
async function researcher() {
  const persona = sessionStorage.getItem("persona") || "llm";
  const [data, wl, health] = await Promise.all([get("/api/trends?limit=50"), get("/api/watchlist"), get("/health")]);
  WATCH = new Set(wl.topic_ids);
  WATCH_WRITABLE = health.watchlist_writable !== false;
  // persona re-ranking (placeholder): topics in the persona's area first, the model's order otherwise
  const ranked = [...data.topics].map((t) => ({ ...t, _s: (inArea(t, persona) ? 1 : 0) }))
    .sort((a, b) => b._s - a._s || a.rank - b.rank).map((t, i) => ({ ...t, rank: i + 1 }));
  $app.innerHTML = `
    <h1>Researcher view</h1>
    <div class="muted">Re-ranks the same topics for a research persona and lets you keep a watchlist (stored in the API for now; per-user storage in MS3).</div>
    <div class="filters"><label>Persona <select id="persona">${Object.keys(AREAS).filter((a) => a !== "all").map((a) => `<option ${a === persona ? "selected" : ""}>${a}</option>`).join("")}</select></label>
      <span class="muted small">Watchlist: ${WATCH.size} topic(s)${WATCH_WRITABLE ? "" : " · read-only on this deployment"}</span></div>
    <div class="grid">${ranked.map((t) => trendCard(t, WATCH)).join("")}</div>`;
  document.getElementById("persona").onchange = (e) => { sessionStorage.setItem("persona", e.target.value); researcher(); };
}

// ---------------------------------------------------------------- RAG search
async function search() {
  const q = sessionStorage.getItem("q") || "Which new methods are people using to scale inference-time reasoning?";
  $app.innerHTML = `<h1>Search evidence</h1><div class="muted">Query → embedding → ChromaDB top-k (the retrieval step the LLM explanation uses).</div>
    <div class="filters"><input id="q" type="text" style="flex:1;min-width:260px" value="${esc(q)}"><button id="go">Search</button></div><div id="res"></div>`;
  const run = async () => {
    const v = document.getElementById("q").value; sessionStorage.setItem("q", v);
    document.getElementById("res").innerHTML = "<p class='muted'>Searching…</p>";
    // the query is URL-encoded; results are paper chunks from ChromaDB, rendered like posts by postHtml()
    try { const r = await get(`/api/search?q=${encodeURIComponent(v)}&k=8`); document.getElementById("res").innerHTML = `<div class="card">${r.results.map(postHtml).join("")}</div>`; }
    catch (e) { document.getElementById("res").innerHTML = `<p class="err">${esc(e.message)}</p>`; }
  };
  document.getElementById("go").onclick = run;
  document.getElementById("q").onkeydown = (e) => e.key === "Enter" && run();
  run();
}

// ---------------------------------------------------------------- router
// Hash routing: the part after # never reaches the server, so nginx only ever serves index.html + app.js;
// the screen is re-rendered on every hashchange.
async function route() {
  const h = location.hash || "#/";
  if (h in LIST_SCREENS) sessionStorage.setItem("lastList", h);
  // a topic page highlights the tab it was opened from, not always the dashboard
  const current = h.startsWith("#/topic") ? lastList() : h;
  document.querySelectorAll("nav a").forEach((a) => a.classList.toggle("active", current === a.getAttribute("href")));
  try {
    if (h.startsWith("#/topic/")) await topicDetail(+h.split("/")[2]);
    else if (h === "#/researcher") await researcher();
    else if (h === "#/search") await search();
    else await dashboard();
  } catch (e) {
    $app.innerHTML = `<p class="err">Could not load data: ${esc(e.message)}</p><p class="muted">Is the pipeline finished? Try <code>just run</code> and check <code>docker compose logs api</code>.</p>`;
  }
}
// header: which trends snapshot the API serves right now (the API picks up new pipeline runs by itself)
get("/health").then((h) => (document.getElementById("dataver").textContent = `data snapshot ${h.trends_snapshot || "–"}`)).catch(() => {});
window.addEventListener("hashchange", route);
route();
