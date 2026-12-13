// Building blocks used on several screens: loading / error / empty states, keyword chips, a post or paper.
// React escapes every string it renders, so scraped post text cannot inject HTML (the old app needed esc()).
import { useEffect, useState } from "react";
import { isPaper, postDate, postParts, postText, sourceLabel } from "../lib/format.js";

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

// `n` (optional): the number this item is cited with in the explanation above it ("[2]"), shown before its title.
export function Post({ p, n }) {
  const paper = isPaper(p);
  const num = n ? <span className="cite-n">{n}</span> : null;
  const meta = (
    <div className="meta">
      {[sourceLabel(p), postDate(p)].filter(Boolean).join(" · ")}
      {p.score != null && !paper && ` · ▲${p.score}`}
      {p.similarity != null && ` · sim ${p.similarity}`}
      {p.match && p.match !== "semantic" && ` · ${p.match === "both" ? "exact + semantic" : "exact match"}`}
    </div>
  );
  if (paper) {
    const link = (inner) => (p.url ? <a href={p.url} target="_blank" rel="noreferrer">{inner}</a> : inner);
    return (
      <div className="post">
        <div style={{ marginBottom: 4 }}>{num}<b>{link(p.title)}</b></div>
        {meta}
        {postText(p)}
      </div>
    );
  }
  // A social post: headline linked to the page it is about, the sites it links to, and the discussion itself.
  const { headline, body, links, href } = postParts(p);
  const ext = (to, inner) => <a href={to} target="_blank" rel="noreferrer">{inner}</a>;
  const discussion = p.url && p.url !== href;
  return (
    <div className="post">
      {meta}
      <div className="post-title">{num}{href ? ext(href, headline) : headline}</div>
      {body && <div className="post-body">{body}</div>}
      {(links.length > 0 || discussion) && (
        <div className="post-links">
          {links.map((l) => <span key={l.href}>{ext(l.href, l.host)}</span>)}
          {discussion && <span>{ext(p.url, p.platform === "hn" ? "discussion on Hacker News" : "source")}</span>}
        </div>
      )}
    </div>
  );
}
