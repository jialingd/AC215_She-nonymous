// Weekly mention curve of a free-text query (/api/posts/search -> weekly), drawn with Recharts.
// metric "share": % of all posts that week (the number to read: total volume grows over time);
// metric "mentions": matching posts per week, stacked by source.
import { Area, AreaChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { toChartRows } from "../lib/format.js";

const SOURCES = [
  { key: "hn", name: "Hacker News", color: "#2f5bd3" },
  { key: "arxiv", name: "arXiv", color: "#9aa9d8" },
  { key: "hf", name: "Hugging Face", color: "#e0a43a" },
];

export default function PostTrendChart({ weekly, metric, height = 260 }) {
  const rows = toChartRows(weekly);
  return (
    <div className="trend-chart" data-testid="post-trend-chart">
      <ResponsiveContainer width="100%" height={height}>
        <AreaChart data={rows} margin={{ top: 8, right: 16, bottom: 0, left: 0 }}>
          <CartesianGrid stroke="#e4e4e0" vertical={false} />
          <XAxis dataKey="week" tick={{ fontSize: 11 }} minTickGap={40} />
          <YAxis tick={{ fontSize: 11 }} width={48} allowDecimals={metric === "share"}
            tickFormatter={(v) => (metric === "share" ? `${v}%` : v)} />
          {metric === "share" ? (
            <>
              <Tooltip formatter={(v) => [`${v}%`, "share of all posts"]} labelFormatter={(w) => `week of ${w}`} />
              <Area type="monotone" dataKey="sharePct" name="share of all posts" stroke="#2f5bd3" fill="#2f5bd3"
                fillOpacity={0.18} strokeWidth={2} isAnimationActive={false} />
            </>
          ) : (
            <>
              <Tooltip labelFormatter={(w) => `week of ${w}`} />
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
