# The ResearchPulse assistant (chat widget, MS4)

A round button in the bottom-right corner of every page opens a chat panel. The assistant answers questions about
AI/ML research trends by calling the api's own functions as tools, and shows the results as cards (a weekly curve,
topic links, papers) next to its answer.

Code: `src/api-service/api/chat.py` (endpoint + agent), `src/frontend-app/src/chat/` (widget) ·
tests: `src/api-service/tests/test_chat.py`, `src/frontend-app/src/lib/chat.test.js`, `src/frontend-app/e2e/app.spec.mjs`.

## Sequence of one question

```mermaid
sequenceDiagram
    actor U as User
    participant W as ChatWidget (React)
    participant N as nginx
    participant A as FastAPI /api/chat
    participant G as Gemini (Vertex AI)
    participant T as tools (same functions as the REST API)
    U->>W: "decision models 最近火吗？" (on any page)
    W->>N: POST /api/chat {messages, context:{page, topic_id}}
    N->>A: proxied, response not buffered (X-Accel-Buffering: no)
    A-->>W: event: meta {llm}
    A->>G: streamGenerateContent (system prompt, history, tool declarations)
    G-->>A: functionCall search_posts{query:"decision models"}
    A-->>W: event: tool  (UI: "Searching all posts for …")
    A->>T: search_posts → post index (embeddings.npy) → weekly curve
    A-->>W: event: card {type: post_trend, weekly…}  (UI draws the chart)
    A->>G: functionResponse {matches, summary, by_quarter, in_topics, examples}
    G-->>A: answer text, streamed
    A-->>W: event: text {delta} … (UI types it out)
    A-->>W: event: done {llm, steps}
```

## Tools

| Tool | Wraps | The model gets | The UI gets (card) |
|---|---|---|---|
| `get_trends(limit)` | `/api/trends` | top topics with P(grow), 7-day volume, WoW | `topics`: links to the topic pages |
| `get_topic(topic_id)` | `/api/topics/{id}` | stats, keywords, related topics, 3 posts | `topic` |
| `search_posts(query)` | `/api/posts/search` | matches, peak, 12-week share ratio, quarterly series, topics, 3 posts | `post_trend`: weekly chart + "Open in Explore" |
| `search_papers(query, k)` | `/api/search` (RAG) | numbered papers for [n] citations | `papers` |

All tools are read-only. The agent runs at most `CHAT_MAX_STEPS` (default 4) tool rounds, then has to answer.

## Design decisions

* **Stateless.** The browser sends the last 12 messages with each request (kept in `sessionStorage`), so any Cloud
  Run instance can answer and nothing is stored on the server.
* **Streaming over SSE** with `fetch` + a small parser (`src/lib/sse.js`); EventSource cannot POST a body.
* **Context-aware.** The page path and the topic id on screen are sent along, so "why is this topic rising?" works.
* **Degrades instead of failing**, like `/explain`: without Gemini (local docker compose, CI, e2e) or when it fails,
  a rule-based router picks the tool (term → `search_posts`, "trending" → `get_trends`, topic page + "why" →
  `get_topic` + `search_papers`, "papers" → `search_papers`) and a template writes the answer (English or Chinese).
  The widget marks such answers "basic mode (no LLM)", and `done.llm_error` says why.
* **Safety.** Tool results are scraped web text; the system prompt says to treat them as data only. Messages are
  limited in number and length (422 otherwise); answers are rendered as text with a tiny Markdown subset, never as HTML.
* **Monitoring.** Every tool call is logged with its arguments and latency (`chat tool search_posts(...) in 312 ms`),
  LLM failures as WARNING, so the existing Cloud Logging queries cover the assistant too.
