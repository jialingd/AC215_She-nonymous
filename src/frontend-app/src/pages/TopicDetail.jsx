// Screen 2: one topic - growth curve, "why is it rising?" (RAG + Gemini), representative posts, related topics.
import { useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { get, useApi } from "../api.js";
import { GrowthChart } from "../components/Charts.jsx";
import { Chips, Loading, Post } from "../components/Common.jsx";
import LoadError from "../components/LoadError.jsx";
import { pct, reasonText } from "../lib/format.js";
import { reducedMotion, splitCitations, useCountUp } from "../lib/motion.js";
import { LIST_SCREENS, lastList } from "../lib/session.js";

// Which colour a source or community gets: papers (arXiv and its categories, conference papers) or discussion
// (Hacker News, Hugging Face). The same two colours as the bars of the growth curve.
const isPaperSource = (name) => name === "arxiv" || /^(cs|stat|math|eess|physics|q-bio|q-fin|econ)\./.test(name);
const sourceKind = (name) => (isPaperSource(name) ? "paper" : "talk");

// /explain is fetched after the page is shown and never blocks it: for a topic the pipeline did not precompute it
// waits on retrieval and Gemini (k=4 must match explanations.k in configs/pipeline.yaml to get the stored answer).
// The explanation cites its evidence as [1], [2], and the list below it carries the same numbers. Pointing at a
// marker lights up the paper it cites, pointing at a paper lights up its markers, and a click (or Enter) on a marker
// scrolls to the paper.
function Explanation({ id }) {
  const [state, setState] = useState({ loading: true });
  const [lit, setLit] = useState([]);  // evidence numbers that are highlighted now
  const goTo = (n) => {
    document.getElementById(`evidence-${n}`)?.scrollIntoView({ behavior: reducedMotion() ? "auto" : "smooth", block: "center" });
    setLit([n]);
  };
  useEffect(() => {
    let alive = true;
    setState({ loading: true });
    get(`/api/topics/${id}/explain?k=4`)
      .then((e) => alive && setState({ e }))
      .catch((error) => alive && setState({ error }));
    return () => {
      alive = false;
    };
  }, [id]);

  if (state.loading) return <div id="explain" className="muted">Retrieving evidence…</div>;
  if (state.error) {
    return <div id="explain"><span className="err">explanation unavailable: {state.error.message}</span></div>;
  }
  const { e } = state;
  const llm = e.llm ? e.llm : e.llm_error ? `unavailable (${e.llm_error})` : "not configured";
  const fromPosts = e.evidence_type === "topic_posts";
  return (
    <>
      <div className="explain">
        {splitCitations(e.explanation).map((part, i) => (!part.cites ? part.text : (
          <span key={i} className={`cite${part.cites.some((n) => lit.includes(n)) ? " lit" : ""}`} role="link" tabIndex={0}
            title="show the source" onMouseEnter={() => setLit(part.cites)} onMouseLeave={() => setLit([])}
            onFocus={() => setLit(part.cites)} onBlur={() => setLit([])}
            onClick={() => goTo(part.cites[0])} onKeyDown={(ev) => ev.key === "Enter" && goTo(part.cites[0])}>
            {part.text}
          </span>
        )))}
      </div>
      <div className="small muted" style={{ margin: "8px 0" }}>
        {fromPosts
          ? "based on this topic’s own posts (the paper knowledge base has no close match)"
          : `retrieval query: “${e.query}”`} · LLM: {llm}
        {e.precomputed && e.generated_at ? ` · generated ${e.generated_at.slice(0, 10)}` : ""}</div>
      {e.evidence.map((p, i) => (
        <div key={i} id={`evidence-${i + 1}`} className={`evidence${lit.includes(i + 1) ? " lit" : ""}`}
          onMouseEnter={() => setLit([i + 1])} onMouseLeave={() => setLit([])}>
          <Post p={p} n={i + 1} />
        </div>
      ))}
    </>
  );
}

function Related({ rows }) {
  if (!rows || !rows.length) return <span className="muted">–</span>;
  return rows.map((r) => {
    const nums = [r.semantic != null ? `sim ${r.semantic.toFixed(2)}` : "", r.correlation != null ? `corr ${r.correlation.toFixed(2)}` : ""]
      .filter(Boolean).join(" · ");
    return (
      <div key={r.topic_id} className="related">
        <Link to={`/topic/${r.topic_id}`}>{r.label}</Link>
        {nums && <span className="muted small"> {nums}</span>}
        <Chips items={(r.reasons || []).map((k) => reasonText(k, r))} />
      </div>
    );
  });
}

export default function TopicDetail() {
  const { id } = useParams();
  const { loading, error, data: d } = useApi(() => get(`/api/topics/${id}`), [id]);
  if (loading) return <Loading />;
  if (error) return <LoadError error={error} />;

  return <Topic d={d} id={id} />;
}

// The loaded page. Its own component, so the forecast can count up from the moment the data is there.
function Topic({ d, id }) {
  const t = d.trend || {};
  const papers = Object.entries(d.topic.arxiv_ids || {});
  const back = lastList();
  const communities = Object.entries(d.topic.communities || {});
  const most = Math.max(1, ...communities.map(([, n]) => n));
  const percent = useCountUp(t.confidence == null ? null : Math.round(100 * t.confidence));
  return (
    <>
      <Link className="back" to={back}>← {LIST_SCREENS[back]}</Link>
      <h1>{d.topic.label}</h1>
      <Chips items={d.topic.keywords} />
      <div className="trend-stats four">
        <div><div className="num hot" id="likely">{percent != null ? `${percent}%` : "–"}</div><div className="lbl">Likely to<br />grow</div></div>
        <div><div className="num">{t.volume_7d ?? "–"}</div><div className="lbl">Posts, 7 d</div></div>
        <div><div className={`num ${t.growth_wow > 0 ? "up" : "down"}`}>{t.growth_wow != null ? pct(t.growth_wow) : "–"}</div><div className="lbl">Week over week</div></div>
        <div><div className="num">{d.topic.size}</div><div className="lbl">Posts in total</div></div>
      </div>
      <div className="small muted meta-line sources">
        sources:{Object.entries(d.topic.platforms || {}).map(([k, v]) => (
          <span key={k} className={`source source-${sourceKind(k)}`}>{k} {v}</span>
        ))}
      </div>
      <div className="two">
        <div>
          <div className="card"><h2 className="card-title">Growth curve</h2><GrowthChart daily={d.daily} /></div>
          <div className="card spaced"><h2 className="card-title">Why is it rising?</h2><Explanation id={id} /></div>
          <div className="card spaced">
            <h2 className="card-title">Representative posts</h2>
            {d.representative_posts.map((p) => <Post key={p.post_id} p={p} />)}
          </div>
        </div>
        <div>
          <div className="card">
            <h2 className="card-title">Linked papers</h2>
            {papers.length ? papers.map(([a, n]) => (
              <div key={a}>
                <a className="paper-link" href={`https://arxiv.org/abs/${a}`} target="_blank" rel="noreferrer">arXiv:{a}</a>{" "}
                <span className="muted small">({n} mentions)</span>
              </div>
            )) : <span className="muted">none found</span>}
          </div>
          <div className="card spaced">
            <h2 className="card-title">Communities</h2>
            {communities.map(([c, n]) => (
              <div key={c} className={`share share-${sourceKind(c)}`}>
                <span className="share-name">{c}</span>
                <span className="share-track"><span className="share-fill" style={{ width: `${Math.max(2, Math.round((100 * n) / most))}%` }} /></span>
                <span className="muted small">{n}</span>
              </div>
            ))}
          </div>
          <div className="card spaced"><h2 className="card-title">Related topics</h2><Related rows={d.related_topics} /></div>
        </div>
      </div>
    </>
  );
}
