// Building blocks used on several screens: loading / error / empty states, keyword chips, a post or paper.
// React escapes every string it renders, so scraped post text cannot inject HTML (the old app needed esc()).
import { useEffect, useState } from "react";
import { isPaper, postDate, postText } from "../lib/format.js";

// After a few seconds of waiting, explain why: the api scales to zero, and a cold instance first loads the data.
export function Loading({ text = "Loading…", id, slowAfterMs = 4000 }) {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const t = setTimeout(() => setSlow(true), slowAfterMs);
    return () => clearTimeout(t);
  }, [slowAfterMs]);
  return (
    <>
      <p id={id} className="muted">{text}</p>
      {slow && <p className="muted small slow-hint">Waking up the server – the first request after a quiet period can
        take up to a minute while the latest data is loaded.</p>}
    </>
  );
}

export const ErrorMsg = ({ prefix, error }) => (
  <p className="err">{prefix ? `${prefix}: ` : ""}{error?.message || String(error)}</p>
);

export const Chips = ({ items = [] }) => (
  <div className="chips">{items.map((k) => <span key={k} className="chip">{k}</span>)}</div>
);

export function Post({ p }) {
  const paper = isPaper(p);
  const link = (inner) => (p.url ? <a href={p.url} target="_blank" rel="noreferrer">{inner}</a> : inner);
  const meta = [p.platform, p.community, postDate(p)].filter(Boolean).join(" · ");
  return (
    <div className="post">
      {paper && <div style={{ marginBottom: 4 }}><b>{link(p.title)}</b></div>}
      <div className="meta">
        {meta}
        {p.score != null && !paper && ` · ▲${p.score}`}
        {p.similarity != null && ` · sim ${p.similarity}`}
        {p.match && p.match !== "semantic" && ` · ${p.match === "both" ? "exact + semantic" : "exact match"}`}
        {p.url && <> · <a href={p.url} target="_blank" rel="noreferrer">source</a></>}
      </div>
      {postText(p)}
    </div>
  );
}
