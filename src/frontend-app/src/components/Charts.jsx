// Small hand-drawn SVG charts (no library): the 28-day sparkline on a trend card and the topic growth curve.
// The weekly mention curve of the Explore screen uses Recharts (PostTrendChart.jsx).
import { useState } from "react";
import { binDaily } from "../lib/format.js";
import { useInView } from "../lib/motion.js";

// The sparkline stretches to the width of its card (the stroke keeps its thickness: vector-effect in styles.css).
// `drawn` (default true): false keeps the line hidden; when it turns true the line is drawn from left to right and a
// dot marks today at its end (styles.css, "motion"). The dot is HTML, not SVG: the SVG is stretched, a circle in it
// would be an ellipse.
export function Sparkline({ values = [], w = 280, h = 40, drawn = true }) {
  if (values.length < 2) return null;
  const max = Math.max(1, ...values);
  const y = (v) => h - (v / max) * (h - 2) - 1;
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * w},${y(v)}`);
  return (
    <div className={`spark-wrap${drawn ? " drawn" : ""}`} aria-hidden="true">
      <div className="spark-line">
        <svg className="spark" height={h} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none">
          <path d={`M${pts.join(" L")}`} />
        </svg>
      </div>
      <span className="spark-dot" style={{ top: `${(y(values.at(-1)) / h) * 100}%` }} />
    </div>
  );
}

// The bars rise from left to right when the chart scrolls into view. Moving the pointer over the chart (or tapping a
// bar) reads out that week under it, in place of the legend.
export function GrowthChart({ daily, w = 640, h = 160 }) {
  const [ref, seen] = useInView();
  const [at, setAt] = useState(null);
  const { bins, unit } = binDaily(daily);
  const max = Math.max(1, ...bins.map((d) => (d.hn || 0) + (d.hf || 0) + (d.arxiv || 0)));
  const bw = w / Math.max(bins.length, 1);
  const bwi = Math.max(bw * 0.8, 0.5);
  return (
    <>
      <svg ref={ref} className={`chart${seen ? " seen" : ""}`} width="100%" viewBox={`0 0 ${w} ${h}`} role="img"
        aria-label="posts per period" onMouseLeave={() => setAt(null)}>
        {bins.map((d, i) => {
          const hr = (((d.hn || 0) + (d.hf || 0)) / max) * (h - 20);
          const hx = ((d.arxiv || 0) / max) * (h - 20);
          const tip = `${d.day}: ${d.hn || 0} HN, ${d.arxiv || 0} arXiv${d.hf ? `, ${d.hf} HF` : ""}`;
          return (
            <g key={d.day} className={at === i ? "at" : undefined} onMouseEnter={() => setAt(i)}
              style={{ "--wait": `${Math.round((i / bins.length) * 500)}ms` }}>
              <rect className="hit" x={i * bw} y={0} width={bw} height={h - 14} />
              <rect className="bar" x={i * bw} y={h - 14 - hr} width={bwi} height={hr}><title>{tip}</title></rect>
              <rect className="barx" x={i * bw} y={h - 14 - hr - hx} width={bwi} height={hx}><title>{tip}</title></rect>
            </g>
          );
        })}
        <text x="0" y={h - 2}>{daily[0]?.day ?? ""}</text>
        <text x={w} y={h - 2} textAnchor="end">{daily.at(-1)?.day ?? ""}</text>
      </svg>
      <div className="small muted chart-key" id="chart-key">
        {at == null || !bins[at] ? `${unit} posts` : <b>{unit === "weekly" ? `week of ${bins[at].day}` : bins[at].day}</b>}
        <span><i className="key key-talk" />{at != null && bins[at] ? `${(bins[at].hn || 0) + (bins[at].hf || 0)} ` : ""}Hacker News / Hugging Face</span>
        <span><i className="key key-paper" />{at != null && bins[at] ? `${bins[at].arxiv || 0} ` : ""}arXiv papers</span>
      </div>
    </>
  );
}
