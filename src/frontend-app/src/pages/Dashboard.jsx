// Screen 1: Emerging AI/ML research trends (the LSTM's ranking, /api/trends) and, on its right, "Hot right now":
// what Hacker News and Hugging Face discuss now (/api/hot). Left = a forecast, right = the present.
import { useState } from "react";
import { get, useApi } from "../api.js";
import { Loading } from "../components/Common.jsx";
import { HotTopicsRail } from "../components/HotRail.jsx";
import LoadError from "../components/LoadError.jsx";
import TrendCard from "../components/TrendCard.jsx";
import { AREAS, inArea } from "../lib/format.js";
import { load, save } from "../lib/session.js";

export default function Dashboard() {
  const [area, setArea] = useState(() => load("area", "all"));
  const { loading, error, data } = useApi(() => get("/api/trends?limit=50"), []);
  if (loading) return <Loading />;
  if (error) return <LoadError error={error} />;

  const items = data.topics.filter((t) => inArea(t, area));
  const ranking = data.ranked_by === "lstm" ? "the LSTM’s likelihood to grow" : "rule score (LSTM not trained yet)";
  const sources = Object.entries(data.platforms || {}).map(([k, v]) => `${k} ${v}`).join(", ");
  return (
    <>
      <h1>Emerging AI/ML research trends</h1>
      <p className="sub">Topics most likely to grow in the next 7 days</p>
      <div className="muted small meta-line">
        as of {data.asof} · model {data.model_version} · ranked by {ranking} · snapshot {data.snapshot_id} · sources {sources}
      </div>
      <div className="with-rail">
        <section>
          <div className="filters">
            <label>
              Research area{" "}
              <select id="area" value={area} onChange={(e) => { setArea(e.target.value); save("area", e.target.value); }}>
                {Object.keys(AREAS).map((a) => <option key={a}>{a}</option>)}
              </select>
            </label>
          </div>
          {items.length ? (
            <div className="grid">{items.map((t) => <TrendCard key={t.topic_id} t={t} />)}</div>
          ) : (
            <p className="muted">No topics in this area.</p>
          )}
        </section>
        <HotTopicsRail />
      </div>
    </>
  );
}
