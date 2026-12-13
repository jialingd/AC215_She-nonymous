// Small hand-drawn SVG charts (no library): the 28-day sparkline on a trend card and the topic growth curve.
// The weekly mention curve of the Explore screen uses Recharts (PostTrendChart.jsx).
import { binDaily } from "../lib/format.js";

// The sparkline stretches to the width of its card (the stroke keeps its thickness: vector-effect in styles.css).
export function Sparkline({ values = [], w = 280, h = 40 }) {
  if (values.length < 2) return null;
  const max = Math.max(1, ...values);
  const pts = values.map((v, i) => `${(i / (values.length - 1)) * w},${h - (v / max) * (h - 2) - 1}`);
  return (
    <svg className="spark" height={h} viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden="true">
      <path d={`M${pts.join(" L")}`} />
    </svg>
  );
}

export function GrowthChart({ daily, w = 640, h = 160 }) {
  const { bins, unit } = binDaily(daily);
  const max = Math.max(1, ...bins.map((d) => (d.hn || 0) + (d.hf || 0) + (d.arxiv || 0)));
  const bw = w / Math.max(bins.length, 1);
  const bwi = Math.max(bw * 0.8, 0.5);
  return (
    <>
      <svg className="chart" width="100%" viewBox={`0 0 ${w} ${h}`} role="img" aria-label="posts per period">
        {bins.map((d, i) => {
          const hr = (((d.hn || 0) + (d.hf || 0)) / max) * (h - 20);
          const hx = ((d.arxiv || 0) / max) * (h - 20);
          const tip = `${d.day}: ${d.hn || 0} HN, ${d.arxiv || 0} arXiv${d.hf ? `, ${d.hf} HF` : ""}`;
          return (
            <g key={d.day}>
              <rect className="bar" x={i * bw} y={h - 14 - hr} width={bwi} height={hr}><title>{tip}</title></rect>
              <rect className="barx" x={i * bw} y={h - 14 - hr - hx} width={bwi} height={hx}><title>{tip}</title></rect>
            </g>
          );
        })}
        <text x="0" y={h - 2}>{daily[0]?.day ?? ""}</text>
        <text x={w} y={h - 2} textAnchor="end">{daily.at(-1)?.day ?? ""}</text>
      </svg>
      <div className="small muted chart-key">
        {unit} posts
        <span><i className="key key-talk" />Hacker News / Hugging Face</span>
        <span><i className="key key-paper" />arXiv papers</span>
      </div>
    </>
  );
}
