// Explore a term: type anything ("decision models") and see how often posts mention it, week by week, over the
// whole warehouse (~3 years, every source) - whether or not it became its own topic or made the top 50.
// /api/posts/search: semantic match on the cached post embeddings + exact-phrase match, aggregated per week.
// The query lives in the URL (#/explore?q=...), so a result can be shared or bookmarked.
import { useEffect, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { get, qs } from "../api.js";
import { Post } from "../components/Common.jsx";
import PostTrendChart from "../components/PostTrendChart.jsx";
import { trendSentence } from "../lib/format.js";
import { save } from "../lib/session.js";

const EXAMPLES = ["decision models", "test-time compute", "mixture of experts", "state space model", "world models"];
const MODES = { hybrid: "semantic + exact", semantic: "semantic only", lexical: "exact phrase only" };
const THRESHOLDS = ["0.35", "0.40", "0.45", "0.50", "0.55", "0.60"];

function Result({ r, metric }) {
  const m = r.matches;
  return (
    <>
      <p className="lead">{trendSentence(r)}</p>
      <div className="small muted">
        {m.lexical.toLocaleString("en-US")} exact · {m.semantic.toLocaleString("en-US")} semantic
        (similarity ≥ {r.min_sim}) · {m.searched.toLocaleString("en-US")} posts searched
        {!r.semantic_available && " · semantic search unavailable for this snapshot, exact matches only"}
      </div>
      {m.total > 0 && (
        <>
          <div className="card spaced">
            <PostTrendChart weekly={r.weekly} metric={metric} />
            {r.partial_last_week && <div className="small muted">The last week is not complete yet.</div>}
          </div>
          <div className="two spaced">
            <div className="card">
              <h2 className="card-title">Example posts</h2>
              {r.posts.map((p) => <Post key={p.post_id} p={p} />)}
            </div>
            <div className="card">
              <h2 className="card-title">Where it sits in the topic model</h2>
              {r.topics.length ? r.topics.map((t) => (
                <div key={t.topic_id} className="topic-share">
                  {t.topic_id === -1 ? <span>not in any topic (outliers)</span>
                    : <Link to={`/topic/${t.topic_id}`}>{t.label}</Link>}
                  <span className="muted small"> {t.posts} posts · {Math.round(100 * t.share_of_matches)}%</span>
                </div>
              )) : <span className="muted">–</span>}
              <p className="small muted">If most matches are outliers or spread over many topics, the term has not
                become a topic of its own (yet).</p>
            </div>
          </div>
        </>
      )}
    </>
  );
}

export default function Explore() {
  const [params, setParams] = useSearchParams();
  const navigate = useNavigate();
  const q = params.get("q") || "";
  const mode = params.get("mode") || "hybrid";
  const minSim = params.get("min_sim") || "";
  const [input, setInput] = useState(q);
  const [metric, setMetric] = useState("share");
  const [res, setRes] = useState({});

  useEffect(() => setInput(q), [q]);
  useEffect(() => {
    if (q.trim().length < 3) {
      setRes({});
      return undefined;
    }
    let alive = true;
    setRes({ loading: true });
    get(`/api/posts/search?${qs({ q, mode, min_sim: minSim || null, k: 8 })}`)
      .then((data) => alive && setRes({ data }))
      .catch((error) => alive && setRes({ error }));
    return () => {
      alive = false;
    };
  }, [q, mode, minSim]);

  const update = (patch) => {
    const next = { q, mode, min_sim: minSim, ...patch };
    setParams(Object.fromEntries(Object.entries(next).filter(([k, v]) => v && !(k === "mode" && v === "hybrid"))));
  };
  const tooShort = input.trim().length > 0 && input.trim().length < 3;

  return (
    <>
      <h1>Explore a term</h1>
      <div className="muted">How often do Hacker News, arXiv and Hugging Face posts mention it, week by week? Works for
        any term, also ones the topic model did not turn into a topic.</div>
      <form className="filters" onSubmit={(e) => { e.preventDefault(); if (!tooShort) update({ q: input.trim() }); }}>
        <input id="pq" type="text" className="grow" placeholder="e.g. decision models" value={input}
          onChange={(e) => setInput(e.target.value)} aria-label="term to explore" />
        <button id="pgo" type="submit" disabled={tooShort}>Show trend</button>
        <select id="pmode" value={mode} onChange={(e) => update({ mode: e.target.value })} aria-label="match mode">
          {Object.entries(MODES).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
        </select>
        <label className="small">min similarity{" "}
          <select id="pmin" value={minSim} onChange={(e) => update({ min_sim: e.target.value })}>
            <option value="">default</option>
            {THRESHOLDS.map((t) => <option key={t}>{t}</option>)}
          </select>
        </label>
        <select id="pmetric" value={metric} onChange={(e) => setMetric(e.target.value)} aria-label="chart metric">
          <option value="share">% of all posts</option>
          <option value="mentions">posts per week by source</option>
        </select>
      </form>
      {tooShort && <p className="muted small">Type at least 3 characters.</p>}

      <div id="pres">
        {!q && (
          <div className="chips">
            <span className="muted small">Try:</span>
            {EXAMPLES.map((x) => (
              <button key={x} type="button" className="chip chip-btn" onClick={() => update({ q: x })}>{x}</button>
            ))}
          </div>
        )}
        {res.loading && <p className="muted">Searching posts…</p>}
        {res.error && <p className="err">Search failed: {res.error.message}</p>}
        {res.data && <Result r={res.data} metric={metric} />}
        {res.data && (
          <p className="small">
            <a href="#/search" onClick={(e) => { e.preventDefault(); save("q", q); navigate("/search"); }}>
              Search the conference papers for “{q}” →
            </a>
          </p>
        )}
      </div>
    </>
  );
}
