// Tool results inside the chat, rendered with the same components as the screens (cards come from api/chat.py).
import { Link } from "react-router-dom";
import { Post } from "../components/Common.jsx";
import PostTrendChart from "../components/PostTrendChart.jsx";
import { pct } from "../lib/format.js";
import { qs } from "../api.js";

const conf = (p) => (p == null ? "–" : `${Math.round(100 * p)}%`);

function TrendCardMini({ c }) {
  return (
    <div className="chat-card" data-testid="chat-card-post-trend">
      <div className="small"><b>“{c.query}”</b> · {c.matches.total.toLocaleString("en-US")} posts · % of all posts per week</div>
      {c.matches.total > 0 && <PostTrendChart weekly={c.weekly} metric="share" height={150} />}
      <Link className="small" to={`/explore?${qs({ q: c.query })}`}>Open in Explore →</Link>
    </div>
  );
}

function TopicsCard({ c }) {
  return (
    <div className="chat-card" data-testid="chat-card-topics">
      {c.topics.map((t) => (
        <div key={t.topic_id} className="small">
          <span className="rank">#{t.rank}</span>
          <Link to={`/topic/${t.topic_id}`}>{t.label || `topic ${t.topic_id}`}</Link>
          <span className="muted"> · {conf(t.p_grow)} likely to grow</span>
        </div>
      ))}
    </div>
  );
}

function TopicCard({ c }) {
  return (
    <div className="chat-card" data-testid="chat-card-topic">
      <Link to={`/topic/${c.topic_id}`}><b>{c.label}</b></Link>
      <div className="small muted">
        {conf(c.p_grow)} likely to grow · 7d posts {c.volume_7d ?? "–"} · week over week {c.growth_wow == null ? "–" : pct(c.growth_wow)}
      </div>
    </div>
  );
}

function PapersCard({ c }) {
  if (!c.papers.length) return null;
  return (
    <div className="chat-card" data-testid="chat-card-papers">
      {c.papers.slice(0, 4).map((p, i) => <Post key={i} p={{ ...p, text: String(p.text || "").slice(0, 220) }} />)}
    </div>
  );
}

const CARDS = { post_trend: TrendCardMini, topics: TopicsCard, topic: TopicCard, papers: PapersCard };

export default function ChatCard({ card }) {
  const C = CARDS[card.type];
  return C ? <C c={card} /> : null;
}
