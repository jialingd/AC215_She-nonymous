# frontend – ResearchPulse web app (React)

Single-page app in **React 18 + React Router (hash routes) + Recharts**, built with **Vite** into static files that
**nginx** serves (`Dockerfile`, multi-stage). nginx also proxies `/api`, `/health`, `/docs`, `/openapi.json` to the
FastAPI service, so the browser talks to one origin and the api needs no CORS (`nginx.conf.template`).

| Route | Screen | API calls |
|---|---|---|
| `#/` | Emerging trends: ranked topic cards (rank, 28-day curve, *likely to grow*, posts in 7 days, week over week), research-area filter; on their right **"Hot right now"** (`components/HotRail.jsx`): the discussion topics of the last 7 days on Hacker News + Hugging Face articles, up to 30, two stories each | `/api/trends?limit=50`, `/api/hot?limit=30` |
| `#/topic/:id` | Topic detail: growth curve, "why is it rising?" (RAG + Gemini), posts, related topics | `/api/topics/{id}`, `/api/topics/{id}/explain` |
| `#/explore?q=…` | **Explore a term (MS4)**: any phrase → weekly mention curve over every warehouse post, example posts, which topics the matches sit in | `/api/posts/search` |
| `#/researcher` | **For you** (called "Researcher view" until 2026-12-12; the route kept its name): persona re-ranking + watchlist; on the right **"Hot articles"**: Hugging Face's 20 trending community articles with the upvotes of the last 7 days | `/api/trends`, `/api/watchlist`, `/health`, `/api/hot/hf-trending?limit=20` |
| `#/search` | Evidence search in the conference-paper knowledge base | `/api/search` |
| `#/about/:section` | **About the data** (`pages/About.jsx`), opened from the footer in a new tab: `model`, `ranking`, `snapshot`, `sources`. Each page explains the item in plain words and shows its current value (model version and backtest result, what the ranking means, the snapshot id and age, posts per source) | `/api/trends?limit=1`, `/api/meta` |

On every page, the small chat bubble with a face in the bottom-right corner opens the **assistant** (MS4): a chat that answers with
the trend data and the paper base and shows charts / topic links / papers as cards (`POST /api/chat`, streamed;
see `docs/assistant.md`).

**Look and themes.** White page, ink-black type, 3px rules instead of boxed cards; Source Serif 4 for headlines and
numbers, Inter for text (Google Fonts, linked in `index.html`; Georgia / the system font without network). All colours
are CSS variables in `src/styles.css`; `html[data-theme="dark"]` redefines them (background `#1f1f1f`). The theme
follows the computer's light / dark setting; the **System / Light / Dark** switch in the header overrides it and is
remembered in the browser (`src/lib/theme.js`, localStorage `rp-theme`; `index.html` applies it before the first
paint). The two list screens use up to 1400 px, the other screens keep the narrower text column.

The header no longer shows the snapshot id, and the Emerging trends screen only says `as of <date>`: model version,
ranking, snapshot and sources moved to the footer (grey links that look like the footer text until hovered).

Every screen has a loading state (after 4 s it explains that the server may be waking up), an error state (`Could not load data: <status>`) and an empty state.

## Code layout

```
index.html              Vite entry, mounts #root
vite.config.mjs         build (dist/), dev server + proxy to the api, Vitest settings
src/main.jsx            React root + HashRouter
src/App.jsx             header / nav (defined once), routes, footer
src/api.js              get() / qs() / useApi(): every backend call
src/lib/motion.js       what moves: in-view detection, the count-up, blocks that rise, citations + motion.test.js;
                        the rules themselves are the "motion" section at the end of src/styles.css
src/lib/format.js       pure helpers (formatting, binning, area filter by whole words, trend sentence) + format.test.js, chat.test.js (Vitest)
src/lib/session.js      sessionStorage helpers (filter, persona, last query, back link)
src/lib/theme.js        light / dark: the visitor's choice or the computer's setting + theme.test.js
src/components/         TrendCard, Charts (SVG sparkline + growth bars), PostTrendChart (Recharts), Common, LoadError,
                        HotRail (the two lists on the right) + HotRail.test.jsx (every state rendered to HTML, no browser)
src/pages/              Dashboard, TopicDetail, Explore, Researcher (the "For you" screen), SearchEvidence,
                        About (the four footer pages) + About.test.jsx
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
npm run test:unit    # Vitest, src/**/*.test.{js,jsx}: 59 tests (CI: lint job)
just e2e             # Playwright in Chromium: 31 tests incl. Explore, the assistant, the two lists, the themes and the motion (CI: e2e job)
```
