// Weekly mention curve of a free-text query (/api/posts/search -> weekly), drawn with Recharts.
// metric "share": % of all posts that week (the number to read: total volume grows over time);
// metric "mentions": matching posts per week, stacked by source.
import { Area, AreaChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { toChartRows } from "../lib/format.js";

const SOURCES = [
  { key: "hn", name: "Hacker News", color: "var(--ink)" },
  { key: "arxiv", name: "arXiv", color: "var(--muted)" },
  { key: "hf", name: "Hugging Face", color: "var(--hot)" },
];
// colours are the theme's CSS variables (styles.css), so the chart follows light / dark
const TICK = { fontSize: 11, fill: "var(--muted)" };
const TIP = { contentStyle: { background: "var(--bg)", border: "1px solid var(--ink)", borderRadius: 0, color: "var(--ink)" },
  labelStyle: { color: "var(--ink)" }, itemStyle: { color: "var(--ink)" } };

export default function PostTrendChart({ weekly, metric, height = 260 }) {
  const rows = toChartRows(weekly);
  return (
    <div className="trend-chart" data-testid="post-trend-chart">
      <ResponsiveContainer width="100%" height={height}>
        <AreaChart data={rows} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="var(--line)" vertical={false} />
          <XAxis dataKey="week" tick={TICK} stroke="var(--muted)" minTickGap={40} />
          <YAxis tick={TICK} stroke="var(--muted)" width={48} allowDecimals={metric === "share"}
            tickFormatter={(v) => (metric === "share" ? `${v}%` : v)} />
          {metric === "share" ? (
            <>
              <Tooltip {...TIP} formatter={(v) => [`${v}%`, "share of all posts"]} labelFormatter={(w) => `week of ${w}`} />
              <Area type="monotone" dataKey="sharePct" name="share of all posts" stroke="var(--accent)" fill="var(--accent)"
                fillOpacity={0.18} strokeWidth={2} isAnimationActive={false} />
            </>
          ) : (
            <>
              <Tooltip {...TIP} labelFormatter={(w) => `week of ${w}`} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              {SOURCES.map((s) => (
                <Area key={s.key} type="monotone" dataKey={s.key} name={s.name} stackId="1" stroke={s.color}
                  fill={s.color} fillOpacity={0.5} isAnimationActive={false} />
              ))}
            </>
          )}
        </AreaChart>
      </ResponsiveContainer>
    </div>
  );
}
