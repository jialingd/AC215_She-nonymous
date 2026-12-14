// The lists on the right of the two list screens. Both describe the present; the cards beside them are the forecast.
//   HotTopicsRail    Emerging trends  GET /api/hot            what Hacker News (+ Hugging Face articles) discussed in
//                                                             the last 7 days of data: topics ranked by heat
//                                                             (trends/hot.py: at most 30, each with at least 3 stories)
//   HotArticlesRail  For you          GET /api/hot/hf-trending Hugging Face's own trending community articles (20),
//                                                             in Hugging Face's order (upvotes of the last 7 days)
// Each list loads on its own and has its own loading / error / empty state, so a slow or failing list never blocks
// the cards. The fetch (HotTopicsRail / HotArticlesRail) and the markup (HotTopicsView / HotArticlesView, which take
// the request state as props) are separate, so HotRail.test.jsx renders every state without a browser or an api.
import { get, useApi } from "../api.js";
import { ago } from "../lib/format.js";

const TOPICS = 30;        // = trends.hot.top_n in configs/pipeline.yaml
const LINES = 2;          // stories shown under a topic
const ARTICLES = 20;      // all Hugging Face returns
const HOT_FROM = 3;       // "×N 🔥 vs usual" from N times the topic's usual weekly heat

const Ext = ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>;
const two = (n) => String(n).padStart(2, "0");
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

function Rail({ id, title, sub, children }) {
  return (
    <aside className="rail" id={id} aria-label={title}>
      <h2>{title}</h2>
      <p className="rail-sub">{sub}</p>
      {children}
    </aside>
  );
}

export function HotTopicsRail() {
  return <HotTopicsView {...useApi(() => get(`/api/hot?limit=${TOPICS}`), [])} />;
}

export function HotTopicsView({ loading, error, data, now }) {
  let body;
  if (loading) body = <p className="muted small" id="hot-loading">Loading hot topics…</p>;
  else if (error) body = <p className="err small" id="hot-error">Hot topics unavailable: {error.message}</p>;
  else if (!data.topics.length) body = <p className="muted small" id="hot-empty">No hot list for this data snapshot yet.</p>;
  else {
    body = (
      <ol className="rail-list" id="hot-topics">
        {data.topics.map((t, i) => (
          <li key={t.hot_topic_id} className="rail-item">
            <span className="rail-rank">{two(i + 1)}</span>
            <div className="rail-body">
              <div className="rail-title">{t.label}</div>
              <div className="rail-meta">
                {[t.hn_stories > 0 && plural(t.hn_stories, "HN story", "HN stories"),
                  t.hf_articles > 0 && plural(t.hf_articles, "HF article", "HF articles")].filter(Boolean).join(" · ")}
                {t.vs_usual != null && t.vs_usual >= HOT_FROM && (
                  <span className="rail-badge">×{Math.round(t.vs_usual)} <span className="flame">🔥</span> vs usual</span>
                )}
              </div>
              {[...(t.stories || []), ...(t.articles || [])].slice(0, LINES).map((s) => (
                <div key={s.post_id} className="rail-line" title={s.title}>
                  <span className="pts">▲{s.score}</span><Ext href={s.url}>{s.title}</Ext>
                </div>
              ))}
            </div>
          </li>
        ))}
      </ol>
    );
  }
  // The daily list (fresh, made last night from that day's posts) says how long ago it was made; the list that
  // comes with a trends snapshot ends a week or more back, so it keeps its end date and promises nothing recent.
  const updated = data?.fresh ? ago(data.generated_at, now) : "";
  let when = "";
  if (updated) when = ` in the last ${data.window_days} days. Updated ${updated}.`;
  else if (data?.asof) when = `, ${data.window_days} days up to ${data.asof}`;
  return <Rail id="hot-rail" title="Hot right now" sub={`Most discussed on Hacker News${when}`}>{body}</Rail>;
}

export function HotArticlesRail() {
  return <HotArticlesView {...useApi(() => get(`/api/hot/hf-trending?limit=${ARTICLES}`), [])} />;
}

export function HotArticlesView({ loading, error, data }) {
  let body;
  if (loading) body = <p className="muted small" id="hf-loading">Loading Hugging Face trending…</p>;
  else if (error) body = <p className="err small" id="hf-error">Hugging Face trending unavailable: {error.message}</p>;
  else if (!data.articles.length) {
    body = <p className="muted small" id="hf-empty">Hugging Face trending articles are not available right now.</p>;
  } else {
    body = (
      <ol className="rail-list" id="hf-trending">
        {data.articles.map((a, i) => (
          <li key={a.url} className="rail-item">
            <span className="rail-rank">{two(i + 1)}</span>
            <div className="rail-body">
              <div className="rail-title"><Ext href={a.url}>{a.title}</Ext></div>
              <div className="rail-meta">
                {[a.author, `▲${a.upvotes_7d ?? a.upvotes} this week`, a.published_at && a.published_at.slice(0, 10)]
                  .filter(Boolean).join(" · ")}
              </div>
            </div>
          </li>
        ))}
      </ol>
    );
  }
  const stale = data?.stale ? " (could not refresh, showing the last list)" : "";
  return <Rail id="hf-rail" title="Hot articles" sub={`Trending on Hugging Face${stale}`}>{body}</Rail>;
}
