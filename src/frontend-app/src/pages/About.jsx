// "About the data" pages, opened from the footer: #/about/model, /ranking, /snapshot, /sources.
// They hold what used to be one technical line under the page title ("model … · ranked by … · snapshot … ·
// sources …"): each page says in plain words what the item is and shows the current values, read from
// /api/trends (model version, ranking, snapshot id, posts per source) and /api/meta (when the snapshot was made,
// its age, how the model did on past data). /api/meta is optional: without it the page shows what it has.
import { Link, useParams } from "react-router-dom";
import { get, useApi } from "../api.js";
import { Loading } from "../components/Common.jsx";
import LoadError from "../components/LoadError.jsx";

export const ABOUT = [
  { key: "model", name: "Model" },
  { key: "ranking", name: "Ranking" },
  { key: "snapshot", name: "Snapshot" },
  { key: "sources", name: "Sources" },
];

// what each source code of the warehouse is, as a reader would say it
const SOURCE = {
  arxiv: ["arXiv", "research papers; they define most topics"],
  hn: ["Hacker News", "AI / ML stories and their points and comments"],
  hf: ["Hugging Face Daily Papers", "papers featured by the community: a sign of attention, not counted as extra posts"],
  hf_article: ["Hugging Face articles", "blog posts and community articles"],
};
const n = (v) => (typeof v === "number" ? v.toLocaleString("en-US") : "–");
const pct = (v) => (typeof v === "number" ? `${Math.round(100 * v)}%` : null);
const day = (ts) => (ts ? String(ts).slice(0, 10) : "–");

const Facts = ({ rows }) => (
  <dl className="facts">
    {rows.filter((r) => r && r[1] != null && r[1] !== "").map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}
  </dl>
);

function Model({ t, meta }) {
  const bt = meta?.trends?.metrics?.backtest || {};
  const prec = Object.entries(bt).find(([k]) => k.startsWith("precision_at_"));
  const k = prec ? prec[0].replace("precision_at_", "") : null;
  const lstm = pct(prec?.[1]?.lstm);
  const base = pct(bt.positive_rate_test);
  return (
    <>
      <p className="sub">The forecast on the Emerging trends screen comes from one model.</p>
      <Facts rows={[
        ["Version", t.model_version],
        ["What it is", "one LSTM (a small neural network for sequences) shared by all topics"],
        ["What it reads", "the last 28 days of every topic: posts per day, authors, points and comments, attention on Hugging Face"],
        ["What it predicts", "the chance that a topic gets at least 1.3 times as many posts in the next 7 days as in the last 7: the “Likely to grow” number"],
        lstm && ["Checked on past data", `of its top ${k} topics on earlier days, ${lstm} did grow${base ? `; of all topics, ${base} did` : ""}`],
        ["Trained", meta?.trends ? `${day(meta.trends.created_at)}, with the snapshot it belongs to` : null],
      ]} />
      <p className="muted small">A new model is trained when new data arrives. It replaces this one only if it passes
        the same check on past data and is not clearly worse than the model being served.</p>
    </>
  );
}

function Ranking({ t }) {
  const lstm = t.ranked_by === "lstm";
  return (
    <>
      <p className="sub">The topics are ordered by how likely each one is to grow next week, not by how much it grew last week.</p>
      <Facts rows={[
        ["Ranked by", lstm ? "“Likely to grow”, the model’s forecast" : "a rule-based score (the model could not be trained on this data yet)"],
        ["“Grow” means", "at least 1.3 times as many posts in the next 7 days as in the last 7, and at least 5 posts"],
        ["Who is ranked", "topics with at least 5 posts in the last 7 days"],
        ["Week over week", "what already happened: posts of the last 7 days against the 7 days before. It is shown on the card but does not decide the order"],
      ]} />
      <p className="muted small">A topic that just jumped often falls back the week after, so a high week-over-week
        number alone does not put a topic at the top. For what people discuss right now, see “Hot right now” on
        the <Link to="/">Emerging trends</Link> screen.</p>
    </>
  );
}

function Snapshot({ t, meta }) {
  const f = meta?.freshness || {};
  const age = typeof f.snapshot_age_hours === "number"
    ? (f.snapshot_age_hours < 48 ? `${Math.round(f.snapshot_age_hours)} hours` : `${Math.round(f.snapshot_age_hours / 24)} days`) : null;
  return (
    <>
      <p className="sub">A snapshot is one complete run of the pipeline, frozen under one id: the posts collected, the
        topics found in them and the forecast made from them.</p>
      <Facts rows={[
        ["Snapshot id", <code key="id" id="snapshot-id">{t.snapshot_id || meta?.trends?.snapshot_id || "–"}</code>],
        ["Created", meta?.trends ? day(meta.trends.created_at) : null],
        ["Data as of", t.asof],
        ["Age", age],
      ]} />
      <p className="muted small">The ranking, the topics and the curves all come from the same snapshot, so the numbers on different screens agree. The
        id is the time the run started (UTC) plus a random suffix. When a newer run passes its checks the site
        switches to it by itself, within a minute.</p>
      <p className="small"><a href="/api/meta" target="_blank" rel="noreferrer">Every stage and its version, as JSON</a></p>
    </>
  );
}

function Sources({ t }) {
  const rows = Object.entries(t.platforms || {}).sort((a, b) => b[1] - a[1]);
  const total = rows.reduce((s, [, v]) => s + v, 0);
  return (
    <>
      <p className="sub">The public posts this snapshot was built from.</p>
      <table className="plain" id="sources">
        <thead><tr><th>Source</th><th className="r">Posts</th><th>What it is</th></tr></thead>
        <tbody>
          {rows.map(([key, v]) => (
            <tr key={key}><td>{SOURCE[key]?.[0] || key}</td><td className="r">{n(v)}</td><td className="muted">{SOURCE[key]?.[1] || ""}</td></tr>
          ))}
          <tr><td><b>Total</b></td><td className="r"><b>{n(total)}</b></td><td /></tr>
        </tbody>
      </table>
      <p className="muted small">Posts are collected about 7 days after they appear, when their points and comments
        have settled. That is why “as of” ({t.asof || "–"}) is about a week before today.</p>
    </>
  );
}

// exported for About.test.jsx: each section is plain markup of (t = /api/trends, meta = /api/meta or null)
export const SECTIONS = { model: Model, ranking: Ranking, snapshot: Snapshot, sources: Sources };

export default function About() {
  const { section } = useParams();
  const item = ABOUT.find((a) => a.key === section) || ABOUT[0];
  const Section = SECTIONS[item.key];
  // meta is best effort: a snapshot without manifests still has a page
  const { loading, error, data } = useApi(
    () => Promise.all([get("/api/trends?limit=1"), get("/api/meta").catch(() => null)]), []);
  if (loading) return <Loading />;
  if (error) return <LoadError error={error} />;
  const [t, meta] = data;
  return (
    <>
      <div className="lbl">About the data</div>
      <h1 className="about-title">{item.name}</h1>
      <Section t={t} meta={meta} />
      <p className="small about-nav">
        {ABOUT.filter((a) => a.key !== item.key).map((a) => <Link key={a.key} to={`/about/${a.key}`}>{a.name}</Link>)}
        <Link to="/">← Emerging trends</Link>
      </p>
    </>
  );
}
