import { Link } from "react-router-dom";
import { pct } from "../lib/format.js";
import { useCountUp, useInView } from "../lib/motion.js";
import { Sparkline } from "./Charts.jsx";
import { Chips } from "./Common.jsx";

// One ranked topic: rank, label, 28-day curve, three numbers, keywords.
//   Likely to grow   = confidence: the LSTM's probability that the topic grows >= 1.3x in the next 7 days (a forecast)
//   Week over week   = growth_wow: posts of the last 7 days vs the 7 days before (what already happened);
//                      green when positive, plain ink when negative or flat
// `watch` (the For you screen only): { ids: Set, writable, toggle(id) }.
// When the card scrolls into view its curve is drawn and the forecast counts up to its value; pointing at the card
// draws the curve again (styles.css, "motion").
export default function TrendCard({ t, watch }) {
  const [ref, seen] = useInView();
  const percent = useCountUp(t.confidence == null ? null : Math.round(100 * t.confidence), seen);
  const conf = percent == null ? "n/a" : `${percent}%`;
  const wow = t.growth_wow ?? 0;
  const watching = watch?.ids.has(t.topic_id);
  return (
    <div ref={ref} className={`card trend${seen ? " seen" : ""}`}>
      <div className="trend-head">
        <span className="rank">{String(t.rank).padStart(2, "0")}</span>
        <h3><Link to={`/topic/${t.topic_id}`}>{t.label}</Link></h3>
      </div>
      <Sparkline values={t.sparkline_28d} drawn={seen} />
      <div className="trend-stats">
        <div><div className="num hot">{conf}</div><div className="lbl">Likely to<br />grow</div></div>
        <div><div className="num">{t.volume_7d}</div><div className="lbl">Posts, 7 d</div></div>
        <div><div className={`num ${wow > 0 ? "up" : "down"}`}>{pct(wow)}</div><div className="lbl">Week over week</div></div>
      </div>
      <Chips items={(t.keywords || []).slice(0, 6)} />
      {watch && (
        <div className="watch">
          <button className={`ghost${watching ? " watching" : ""}`} onClick={() => watch.toggle(t.topic_id)}
            disabled={!watch.writable} title={watch.writable ? undefined : "read-only on this deployment"}>
            {watching ? "★ Watching" : "☆ Watch"}
          </button>
        </div>
      )}
    </div>
  );
}
