# frontend – ResearchPulse web app (React)

Single-page app in **React 18 + React Router (hash routes) + Recharts**, built with **Vite** into static files that
**nginx** serves (`Dockerfile`, multi-stage). nginx also proxies `/api`, `/health`, `/docs`, `/openapi.json` to the
FastAPI service, so the browser talks to one origin and the api needs no CORS (`nginx.conf.template`).

| Route | Screen | API calls |
|---|---|---|
| `#/` | Emerging trends: ranked topic cards, research-area filter; above them the **"Hot right now" panel** (`components/HotPanel.jsx`): tab 1 = top 10 discussion topics of the last 7 days (Hacker News + Hugging Face articles), tab 2 = Hugging Face's trending articles (loaded when the tab is opened) | `/api/trends?limit=50`, `/api/hot`, `/api/hot/hf-trending` |
| `#/topic/:id` | Topic detail: growth curve, "why is it rising?" (RAG + Gemini), posts, related topics | `/api/topics/{id}`, `/api/topics/{id}/explain` |
| `#/explore?q=…` | **Explore a term (MS4)**: any phrase → weekly mention curve over every warehouse post, example posts, which topics the matches sit in | `/api/posts/search` |
| `#/researcher` | Persona re-ranking + watchlist | `/api/trends`, `/api/watchlist`, `/health` |
| `#/search` | Evidence search in the conference-paper knowledge base | `/api/search` |

On every page, the round button in the bottom-right corner opens the **assistant** (MS4): a chat that answers with
the trend data and the paper base and shows charts / topic links / papers as cards (`POST /api/chat`, streamed;
see `docs/assistant.md`).

Every screen has a loading state (after 4 s it explains that the server may be waking up), an error state (`Could not load data: <status>`) and an empty state.

## Code layout

```
index.html              Vite entry, mounts #root
vite.config.mjs         build (dist/), dev server + proxy to the api, Vitest settings
src/main.jsx            React root + HashRouter
src/App.jsx             header / nav (defined once), routes, footer
src/api.js              get() / qs() / useApi(): every backend call
src/lib/format.js       pure helpers (formatting, binning, area filter, trend sentence) + format.test.js, chat.test.js (Vitest)
src/lib/session.js      sessionStorage helpers (filter, persona, last query, back link)
src/components/         TrendCard, Charts (SVG sparkline + growth bars), PostTrendChart (Recharts), Common, LoadError
src/pages/              Dashboard, TopicDetail, Explore, Researcher, SearchEvidence
src/chat/               ChatWidget (button + panel), useChat (conversation + streaming), ChatCards
src/lib/sse.js          Server-Sent Events parser for fetch streams; src/lib/markdown.js  safe Markdown subset
e2e/app.spec.mjs        Playwright end-to-end tests (real api on the test snapshot behind the real nginx image)
```

## Run

```bash
just run                      # whole stack in docker compose -> http://localhost:8080
# or, while developing the UI (hot reload), against an api on :8000 (e.g. `just app`):
cd src/frontend-app && npm install && npm run dev      # http://localhost:5173
API_UPSTREAM=https://researchpulse-api-....run.app npm run dev   # against the deployed api
```

## Test and lint

```bash
npm run lint         # ESLint 9 + react + react-hooks rules (CI: lint job)
npm run test:unit    # Vitest, src/**/*.test.js (CI: lint job)
just e2e             # Playwright in Chromium: 16 tests incl. Explore and the assistant (CI: e2e job)
```
