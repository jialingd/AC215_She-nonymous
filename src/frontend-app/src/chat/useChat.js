// Conversation state of the assistant. Each assistant message collects what the stream sends:
// tools (status lines), cards (charts / topics / papers), text (the answer), llm / llmError (from done).
// The conversation is kept in sessionStorage, so it survives page changes and reloads in the same tab.
import { useCallback, useEffect, useRef, useState } from "react";
import { streamChat } from "../api.js";
import { load, save } from "../lib/session.js";

const KEY = "chat";
const SLOW_MS = 5000; // no event for this long -> "waking up the server" hint (cold start)

const restore = () => {
  try {
    return JSON.parse(load(KEY, "[]")).map((m) => ({ ...m, streaming: false }));
  } catch {
    return [];
  }
};

export function useChat(context) {
  const [messages, setMessages] = useState(restore);
  const [busy, setBusy] = useState(false);
  const [slow, setSlow] = useState(false);
  const abortRef = useRef(null);

  useEffect(() => save(KEY, JSON.stringify(messages.slice(-30))), [messages]);

  const patchLast = (fn) => setMessages((ms) => [...ms.slice(0, -1), fn(ms[ms.length - 1])]);

  const send = useCallback(async (text, history) => {
    const q = text.trim();
    if (!q) return;
    const base = history ?? messages;
    const userMsg = { role: "user", content: q };
    setMessages([...base, userMsg, { role: "assistant", content: "", tools: [], cards: [], streaming: true }]);
    setBusy(true);
    setSlow(false);
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    let timer = setTimeout(() => setSlow(true), SLOW_MS);
    const onEvent = (event, data) => {
      clearTimeout(timer);
      setSlow(false);
      timer = setTimeout(() => setSlow(true), SLOW_MS);
      if (event === "text") patchLast((m) => ({ ...m, content: m.content + data.delta }));
      else if (event === "tool") patchLast((m) => ({ ...m, tools: [...m.tools, data] }));
      else if (event === "card") patchLast((m) => ({ ...m, cards: [...m.cards, data] }));
      else if (event === "done") patchLast((m) => ({ ...m, llm: data.llm, llmError: data.llm_error }));
    };
    // only role + content go to the api (the last 12 turns); cards stay in the browser
    const wire = [...base, userMsg].filter((m) => m.content).slice(-12).map(({ role, content }) => ({ role, content }));
    try {
      await streamChat({ messages: wire, context }, onEvent, ctrl.signal);
    } catch (e) {
      if (e.name !== "AbortError") patchLast((m) => ({ ...m, error: e.message }));
    } finally {
      clearTimeout(timer);
      setSlow(false);
      setBusy(false);
      patchLast((m) => ({ ...m, streaming: false }));
    }
  }, [messages, context]);

  const stop = () => abortRef.current?.abort();
  const reset = () => {
    stop();
    setMessages([]);
  };
  // retry the last question: drop the failed answer and the question, then ask again
  const retry = () => {
    const i = messages.map((m) => m.role).lastIndexOf("user");
    if (i >= 0) send(messages[i].content, messages.slice(0, i));
  };
  return { messages, busy, slow, send, stop, reset, retry };
}
