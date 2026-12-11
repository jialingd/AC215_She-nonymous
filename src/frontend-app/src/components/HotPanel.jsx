// "Hot right now" panel on the dashboard: two tabs.
//   Discussion topics    GET /api/hot              what Hacker News (+ Hugging Face articles) discussed in the last
//                                                   7 days of data: topics ranked by heat (trends/hot.py)
//   Hugging Face trending GET /api/hot/hf-trending  Hugging Face's own trending community articles
// Both describe the present; the cards below the panel are the forecast (LSTM). Each tab loads when it is first
// opened and has its own loading / error / empty state, so a slow or failing tab never blocks the dashboard.
import { useState } from "react";
import { get, useApi } from "../api.js";
import { load, save } from "../lib/session.js";
import "./HotPanel.css";

const TABS = [
  { key: "topics", name: "Discussion topics" },
  { key: "hf", name: "Hugging Face trending" },
];

const Ext = ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>;

function HotTopics() {
  const { loading, error, data } = useApi(() => get("/api/hot?limit=10"), []);
  if (loading) return <p className="muted small" id="hot-loading">Loading hot topics…</p>;
  if (error) return <p className="err small" id="hot-error">Hot topics unavailable: {error.message}</p>;
  if (!data.topics.length) {
    return <p className="muted small" id="hot-empty">No hot list for this data snapshot yet.</p>;
  }
  return (
    <>
      <div className="muted small">
        Hacker News stories and Hugging Face articles of the {data.window_days} days up to {data.asof}, grouped into{" "}
        {data.n_topics} discussion topics and ranked by activity.
      </div>
      <ol className="hot-list" id="hot-topics">
        {data.topics.map((t, i) => (
          <li key={t.hot_topic_id} className="hot-item">
            <div>
              <span className="rank">{i + 1}</span>
              <span className="label">{t.label}</span>
              {t.vs_usual != null && t.vs_usual >= 3 && <span className="hot-badge">×{Math.round(t.vs_usual)} vs usual</span>}
            </div>
            <div className="muted small">
              {t.hn_stories} HN {t.hn_stories === 1 ? "story" : "stories"}
              {t.hf_articles > 0 && ` · ${t.hf_articles} Hugging Face`}
            </div>
            {t.stories.map((s) => (
              <div key={s.post_id} className="hot-line" title={s.title}>
                <span className="pts">▲{s.score}</span><Ext href={s.url}>{s.title}</Ext>
              </div>
            ))}
            {t.articles.map((s) => (
              <div key={s.post_id} className="hot-line" title={s.title}>
                <span className="pts">HF ▲{s.score}</span><Ext href={s.url}>{s.title}</Ext>
              </div>
            ))}
            {t.further_reading.map((s) => (
              <div key={s.post_id} className="hot-read hot-line" title={s.title}>
                <span className="tag">further reading</span><Ext href={s.url}>{s.title}</Ext>
              </div>
            ))}
          </li>
        ))}
      </ol>
    </>
  );
}

function HfTrending() {
  const { loading, error, data } = useApi(() => get("/api/hot/hf-trending?limit=5"), []);
  if (loading) return <p className="muted small" id="hf-loading">Loading Hugging Face trending…</p>;
  if (error) return <p className="err small" id="hf-error">Hugging Face trending unavailable: {error.message}</p>;
  if (!data.articles.length) {
    return <p className="muted small" id="hf-empty">Hugging Face trending articles are not available right now.</p>;
  }
  return (
    <>
      <div className="muted small">
        Trending community articles on huggingface.co/blog, in Hugging Face&apos;s own order
        {data.fetched_at && ` · fetched ${data.fetched_at.slice(0, 16).replace("T", " ")} UTC`}
        {data.stale && " (could not refresh, showing the last list)"}
      </div>
      <ol className="hot-list" id="hf-trending">
        {data.articles.map((a, i) => (
          <li key={a.url} className="hot-item">
            <div className="hot-line" title={a.title}>
              <span className="rank">{i + 1}</span><Ext href={a.url}><b>{a.title}</b></Ext>
            </div>
            <div className="muted small">
              {a.author} · ▲{a.upvotes}{a.published_at && ` · ${a.published_at.slice(0, 10)}`}
            </div>
          </li>
        ))}
      </ol>
    </>
  );
}

export default function HotPanel() {
  const [tab, setTab] = useState(() => load("hotTab", "topics"));
  return (
    <section className="card hot-panel" id="hot-panel" aria-label="Hot right now">
      <div className="hot-head">
        <h2>Hot right now</h2>
        <div className="hot-tabs" role="tablist">
          {TABS.map((t) => (
            <button key={t.key} type="button" role="tab" className="hot-tab" aria-selected={tab === t.key}
              onClick={() => { setTab(t.key); save("hotTab", t.key); }}>
              {t.name}
            </button>
          ))}
        </div>
      </div>
      {tab === "topics" ? <HotTopics /> : <HfTrending />}
    </section>
  );
}
