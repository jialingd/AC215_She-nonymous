import { Link } from "react-router-dom";
import { pct } from "../lib/format.js";
import { Sparkline } from "./Charts.jsx";
import { Chips } from "./Common.jsx";

// One ranked topic. confidence = LSTM probability that the topic grows >= 1.3x in the next 7 days.
// `watch` (researcher view only): { ids: Set, writable, toggle(id) }.
export default function TrendCard({ t, watch }) {
  const conf = t.confidence == null ? "n/a" : `${Math.round(100 * t.confidence)}%`;
  return (
    <div className="card">
      <h3>
        <span className="rank">#{t.rank}</span>
        <Link to={`/topic/${t.topic_id}`}>{t.label}</Link>
      </h3>
      <Sparkline values={t.sparkline_28d} />
      <div className="stats">
        <span>P(grow) <b>{conf}</b></span>
        <span>rule score <b>{t.rule_score == null ? "–" : t.rule_score.toFixed(2)}</b></span>
        <span>7d posts <b>{t.volume_7d}</b></span>
        <span className={t.growth_wow >= 0 ? "up" : "down"}>WoW <b>{pct(t.growth_wow ?? 0)}</b></span>
        <span>{t.unique_authors_7d} authors</span>
        <span>{t.cross_platform ? "multi-source ✓" : "single source"}</span>
      </div>
      <Chips items={(t.keywords || []).slice(0, 6)} />
      {watch && (
        <div style={{ marginTop: 10 }}>
          <button className="ghost" onClick={() => watch.toggle(t.topic_id)} disabled={!watch.writable}
            title={watch.writable ? undefined : "read-only on this deployment"}>
            {watch.ids.has(t.topic_id) ? "★ Watching" : "☆ Watch"}
          </button>
        </div>
      )}
    </div>
  );
}
