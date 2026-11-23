// All backend calls go through here: relative /api/... URLs on the same origin. nginx (container) or the Vite
// dev server (npm run dev) forwards them to FastAPI, so the browser never needs the api's address and the api
// needs no CORS. A non-2xx answer throws "<status> <body>", which the page shows (first stop when debugging;
// next: the browser network tab and `docker compose logs api`).
import { useEffect, useState } from "react";
import { createSSEParser } from "./lib/sse.js";

export async function get(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
  return r.json();
}

// POST /api/chat and call onEvent(event, data) for each Server-Sent Event as it arrives (see api/chat.py).
// `signal` (AbortController) stops the stream when the user presses Stop or starts a new chat.
export async function streamChat(body, onEvent, signal) {
  const r = await fetch("/api/chat", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal,
  });
  if (!r.ok) throw new Error(`${r.status} ${(await r.text()).slice(0, 200)}`);
  const parser = createSSEParser(onEvent);
  const reader = r.body.getReader();
  const decoder = new TextDecoder();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parser.feed(decoder.decode(value, { stream: true }));
  }
  parser.end();
}

// Query-string helper: values are URL-encoded (user input goes into /api/posts/search?q=...).
export const qs = (params) => new URLSearchParams(Object.entries(params).filter(([, v]) => v != null)).toString();

// Load one or more endpoints for a screen. state: { loading, error, data }. `deps` re-runs the request
// (e.g. a different topic id). A response that arrives after the screen changed is ignored.
export function useApi(load, deps) {
  const [state, setState] = useState({ loading: true, error: null, data: null });
  useEffect(() => {
    let alive = true;
    setState({ loading: true, error: null, data: null });
    load()
      .then((data) => alive && setState({ loading: false, error: null, data }))
      .catch((error) => alive && setState({ loading: false, error, data: null }));
    return () => {
      alive = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return state;
}
