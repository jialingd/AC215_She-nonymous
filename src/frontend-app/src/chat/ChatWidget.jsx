// The assistant: a small robot in the bottom-right corner of every page that opens a chat panel.
// Answers stream in from POST /api/chat; tool results appear as cards (curve, topics, papers) that link into the
// app. The page the user is on is sent along, so "why is this topic rising?" on a topic page refers to that topic.
import { Fragment, useEffect, useRef, useState } from "react";
import { useLocation } from "react-router-dom";
import { parseBlocks, parseInline } from "../lib/markdown.js";
import ChatCard from "./ChatCards.jsx";
import { useChat } from "./useChat.js";

const TOOL_LABEL = {
  get_trends: () => "Checking the current trend ranking",
  get_topic: () => "Opening the topic",
  search_posts: (a) => `Searching all posts for “${a.query}”`,
  search_papers: (a) => `Searching papers for “${a.query}”`,
};

function Inline({ text }) {
  return parseInline(text).map((s, i) =>
    s.t === "b" ? <b key={i}>{s.v}</b> : s.t === "code" ? <code key={i}>{s.v}</code> : <Fragment key={i}>{s.v}</Fragment>);
}

function RichText({ text }) {
  return parseBlocks(text).map((b, i) => {
    if (b.type === "p") return <p key={i}><Inline text={b.text} /></p>;
    const L = b.ordered ? "ol" : "ul";
    return <L key={i}>{b.items.map((it, j) => <li key={j}><Inline text={it} /></li>)}</L>;
  });
}

// The assistant's face ("clay bot"): a soft lavender head with a dark visor and smiling eyes. Drawn as one inline SVG
// with its own shading (gradient body, a darker layer underneath for thickness, a highlight, a ground shadow), so it
// looks the same on the light and the dark theme and needs no image file. The shape is the button: no frame around it.
function RobotIcon({ size = 60 }) {
  return (
    <svg width={size} height={size} viewBox="0 0 120 120" aria-hidden="true">
      <defs>
        <linearGradient id="bot-body" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0" stopColor="#ddd2ff" /><stop offset="1" stopColor="#8b6cf0" />
        </linearGradient>
        <linearGradient id="bot-visor" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor="#2b2350" /><stop offset="1" stopColor="#120e2a" />
        </linearGradient>
      </defs>
      <ellipse cx="60" cy="114" rx="30" ry="4.5" fill="#000" opacity="0.18" />
      <rect x="57" y="8" width="6" height="16" rx="3" fill="#7c5ce6" /><circle cx="60" cy="8" r="6" fill="#ffd166" />
      <rect x="7" y="50" width="12" height="26" rx="6" fill="#6a4fd6" /><rect x="101" y="50" width="12" height="26" rx="6" fill="#6a4fd6" />
      <rect x="16" y="27" width="88" height="80" rx="30" fill="#6a4fd6" />
      <rect x="16" y="20" width="88" height="80" rx="30" fill="url(#bot-body)" />
      <rect x="24" y="25" width="72" height="16" rx="8" fill="#fff" opacity="0.32" />
      <rect x="27" y="44" width="66" height="34" rx="17" fill="url(#bot-visor)" />
      <path d="M41 65 q6.5 -10 13 0" fill="none" stroke="#7df9d0" strokeWidth="4.5" strokeLinecap="round" />
      <path d="M66 65 q6.5 -10 13 0" fill="none" stroke="#7df9d0" strokeWidth="4.5" strokeLinecap="round" />
      <path d="M34 53 q9 -5 20 -4" fill="none" stroke="#fff" strokeOpacity="0.35" strokeWidth="3" strokeLinecap="round" />
      <path d="M54 87 q6 5 12 0" fill="none" stroke="#4c3aa8" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

function AssistantMessage({ m, onRetry, isLast }) {
  const empty = !m.content && !m.cards.length;
  return (
    <div className="chat-msg assistant">
      {m.tools.map((t, i) => (
        <div key={i} className="chat-tool small muted">
          {m.streaming && i === m.tools.length - 1 && empty ? "⋯ " : "✓ "}
          {(TOOL_LABEL[t.name] || (() => t.name))(t.args || {})}
        </div>
      ))}
      {m.cards.map((c, i) => <ChatCard key={i} card={c} />)}
      {m.content && <div className="chat-text"><RichText text={m.content} /></div>}
      {m.streaming && empty && !m.tools.length && <div className="chat-typing" aria-label="thinking"><span /><span /><span /></div>}
      {m.error && (
        <div className="chat-error">
          Something went wrong: {m.error}{" "}
          {isLast && <button type="button" className="ghost small-btn" onClick={onRetry}>Retry</button>}
        </div>
      )}
      {!m.streaming && !m.error && m.llm === null && (
        <div className="small muted">basic mode (no LLM{m.llmError ? `: ${m.llmError}` : ""})</div>
      )}
    </div>
  );
}

export default function ChatWidget() {
  const { pathname } = useLocation();
  const topicMatch = pathname.match(/^\/topic\/(\d+)/);
  const context = { page: pathname, topic_id: topicMatch ? Number(topicMatch[1]) : null };
  const { messages, busy, slow, send, stop, reset, retry } = useChat(context);
  const [open, setOpen] = useState(false);
  const [input, setInput] = useState("");
  const listRef = useRef(null);
  const inputRef = useRef(null);

  useEffect(() => {
    if (listRef.current) listRef.current.scrollTop = listRef.current.scrollHeight;
  }, [messages, open]);
  useEffect(() => {
    if (open) inputRef.current?.focus();
  }, [open]);

  const submit = (text) => {
    if (busy || !text.trim()) return;
    send(text);
    setInput("");
  };
  const suggestions = topicMatch
    ? ["Why is this topic rising?", "Find papers related to this topic"]
    : ["What is trending this week?", "How often do people mention decision models?", "Find papers on test-time compute"];

  return (
    <>
      {open && (
        <section id="chat-panel" className="chat-panel" role="dialog" aria-label="ResearchPulse assistant">
          <header className="chat-head">
            <div><b>ResearchPulse assistant</b><div className="small muted">asks the trend data and the paper base</div></div>
            <div>
              <button type="button" className="ghost small-btn" onClick={reset} disabled={!messages.length}>New chat</button>
              <button type="button" className="chat-close" onClick={() => setOpen(false)} aria-label="Close the assistant">×</button>
            </div>
          </header>
          <div className="chat-list" ref={listRef}>
            {!messages.length && (
              <div className="chat-empty">
                <p className="muted small">Ask about AI/ML research trends. For example:</p>
                {suggestions.map((s) => (
                  <button key={s} type="button" className="chip chip-btn" onClick={() => submit(s)}>{s}</button>
                ))}
              </div>
            )}
            {messages.map((m, i) => m.role === "user"
              ? <div key={i} className="chat-msg user">{m.content}</div>
              : <AssistantMessage key={i} m={m} onRetry={retry} isLast={i === messages.length - 1} />)}
            {slow && <div className="small muted chat-slow">Waking up the server – the first request after a quiet period can take up to a minute…</div>}
          </div>
          <form className="chat-input" onSubmit={(e) => { e.preventDefault(); submit(input); }}>
            <textarea id="chat-input" ref={inputRef} rows={1} value={input} placeholder="Ask a question…"
              aria-label="Message" maxLength={2000} onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); submit(input); } }} />
            {busy
              ? <button id="chat-stop" type="button" className="ghost" onClick={stop}>Stop</button>
              : <button id="chat-send" type="submit" disabled={!input.trim()}>Send</button>}
          </form>
        </section>
      )}
      <button id="chat-toggle" type="button" className="chat-toggle" onClick={() => setOpen((o) => !o)}
        aria-label={open ? "Close the assistant" : "Open the ResearchPulse assistant"} aria-expanded={open}>
        <RobotIcon />
      </button>
    </>
  );
}
