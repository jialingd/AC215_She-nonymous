# App mock-up (MS2, updated in MS4)

> **These are the MS2 / MS4 wireframes, kept as the design record.** The app changed in MS5 (2026-12-12): a new
> look with a dark mode, a "Hot right now" list on the right of the Emerging trends cards and a "Hot articles" list
> on the right of screen 3, which is now called **For you** (the route is still `#/researcher`); the snapshot id
> left the top bar, and the line under the title only says "as of <date>" (model, ranking, snapshot and sources
> are pages behind the footer). The current screens: [app_design.md §1](app_design.md#1-user-interface).

These wireframes refine the MS1 mock-up after building the app against the real pipeline. Every screen below
is implemented in [`src/frontend-app/`](../src/frontend-app/README.md) and calls the FastAPI backend in
[`src/api-service/`](../src/api-service/README.md). Screenshots of the running app are linked under each wireframe. Sections 1–4 were designed in MS2;
sections 5–6 (Explore a term and the assistant) were added in MS4.

All screens share one top bar: **ResearchPulse** · Emerging trends · Explore a term · Researcher view · Search
evidence, with the data snapshot ID on the right, and a floating assistant button in the bottom-right corner, so every view can be traced to an exact data version
([data_versioning.md](data_versioning.md)).

## 1. Emerging trends dashboard

```text
+-----------------------------------------------------------------------------------+
| ResearchPulse   Emerging trends | Researcher view | Search evidence  snapshot <sid> |
+-----------------------------------------------------------------------------------+
| Emerging AI/ML research trends                                                    |
| as of <date> · model <version> · ranked by LSTM P(grow) · sources <counts>        |
| Research area [ all      v]    Forecast horizon [ 1 week v]                        |
|                                                                                   |
| +-------------------------+  +-------------------------+  +-------------------------+ |
| | #1 topic keywords       |  | #2 topic keywords       |  | #3 topic keywords       | |
| | ~~~~~ 28-day sparkline  |  | ~~~~~ 28-day sparkline  |  | ~~~~~ 28-day sparkline  | |
| | P(grow) 94%  rule -2.45 |  | P(grow) 93%  rule -2.40 |  | P(grow) 91%  rule -1.00 | |
| | 7d posts 37   WoW -59%  |  | 7d posts 10   WoW -39%  |  | 7d posts 9    WoW -55%  | |
| | 23 authors multi-source |  | 7 authors single source |  | 12 authors multi-source | |
| | [kw] [kw] [kw] [kw]     |  | [kw] [kw] [kw] [kw]     |  | [kw] [kw] [kw] [kw]     | |
| +-------------------------+  +-------------------------+  +-------------------------+ |
|  ... more cards; click a card -> topic detail                                     |
+-----------------------------------------------------------------------------------+
```

Screenshot: [01_app_dashboard_emerging_trends.png](evidence/screenshots/01_app_dashboard_emerging_trends.png) ·
API: `GET /api/trends`

## 2. Topic detail

```text
+-----------------------------------------------------------------------------------+
| topic keywords                                                                    |
| [kw] [kw] [kw] [kw] [kw]                                                          |
| P(grow) 90%   7d posts 19   WoW -39%   posts total   sources: arxiv n, hn n       |
|                                                    |                              |
| +-- Growth curve ---------------------------------+ | +-- Linked papers --------+ |
| |   weekly posts by source                        | | | arXiv:xxxx.xxxxx (n)    | |
| |   dark = Hacker News / Hugging Face             | | | arXiv:xxxx.xxxxx (n)    | |
| |   light = arXiv papers         ..||.|||||||     | | +-------------------------+ |
| +-------------------------------------------------+ | +-- Communities ----------+ |
| +-- Why is it rising? ----------------------------+ | | cs.AI n · cs.LG n · hn n | |
| |  explanation (Gemini if GEMINI_API_KEY is set,  | | +-------------------------+ |
| |  otherwise a placeholder)                       | | +-- Related topics -------+ |
| |  retrieval query: "..."                         | | | topic / topic / topic   | |
| |  [venue year · sim 0.55] retrieved paper chunk  | | +-------------------------+ |
| |  [venue year · sim 0.47] retrieved paper chunk  | |                              |
| +-------------------------------------------------+ |                              |
| +-- Representative posts -------------------------+ |                              |
+-----------------------------------------------------------------------------------+
```

Screenshot: [02_app_topic_detail_growth_curve_why_rising.png](evidence/screenshots/02_app_topic_detail_growth_curve_why_rising.png) ·
API: `GET /api/topics/{id}`, `GET /api/topics/{id}/explain`

## 3. Researcher view

*Since 2026-12-12 this screen is called "For you" in the app; the wireframe below is the MS2 design.*

```text
+-----------------------------------------------------------------------------------+
| Researcher view                                                                   |
| re-ranks the same topics for a research persona and keeps a watchlist             |
| Persona [ NLP        v]                         Watchlist: 2 topic(s)             |
|                                                                                   |
| +-------------------------+  +-------------------------+  +-------------------------+ |
| | #1 topic in the persona |  | #2 topic in the persona |  | #3 other topic          | |
| |    's area              |  |    's area              |  |    (model order)        | |
| | P(grow) · 7d · WoW      |  | P(grow) · 7d · WoW      |  | P(grow) · 7d · WoW      | |
| | [ watch / unwatch ]     |  | [ watch / unwatch ]     |  | [ watch / unwatch ]     | |
| +-------------------------+  +-------------------------+  +-------------------------+ |
+-----------------------------------------------------------------------------------+
```

Screenshot: [ms4_07_researcher_view.png](evidence/screenshots/ms4_07_researcher_view.png) ·
API: `GET /api/trends`, `GET /api/watchlist`, `POST` / `DELETE /api/watchlist/{topic_id}`. Placeholder logic:
topics in the persona's area come first, otherwise the model's order is kept. The watchlist is kept in memory in
the API process, and writes need `WATCHLIST_WRITE=true`: the public Cloud Run deployment is read-only (the page
shows "read-only on this deployment" and disables *Watch*), while local docker-compose enables it.

## 4. Search evidence

```text
+-----------------------------------------------------------------------------------+
| Search evidence                                                                   |
| [ Which new methods scale inference-time reasoning in language models?  ] [Search]|
|                                                                                   |
| 1. sim 0.673  [NeurIPS 2025] paper title                                          |
|    retrieved chunk text ...                                                       |
| 2. sim 0.664  [NeurIPS 2025] paper title                                          |
|    retrieved chunk text ...                                                       |
+-----------------------------------------------------------------------------------+
```

Screenshot: [ms4_08_search_evidence.png](evidence/screenshots/ms4_08_search_evidence.png) ·
API: `GET /api/search?q=` (top-k chunks from ChromaDB). Example output:
[retrieval_examples.json](evidence/20261018T195109Z-3cdfed/retrieval_examples.json).

## 5. Explore a term (MS4)

```text
+-----------------------------------------------------------------------------------+
| Explore a term                                                                    |
| how often do HN, arXiv and Hugging Face posts mention a term, week by week        |
| [ diffusion language models ] [Show trend] [semantic + exact v] min sim [dflt v]  |
| [ posts per week by source v]                                                     |
|                                                                                   |
| 6,912 matching posts · peak 129 in the week of <date>                             |
| share of posts, last 12 weeks vs the 12 before: x0.88 (flat)                      |
| 577 exact · 6,874 semantic (similarity >= 0.45) · 297,037 posts searched          |
| +-- Weekly mentions by source -------------------------------------------+        |
| |                                                .|  .||. .|||.|||||     |        |
| | _______________________________________....|||||||||||||||||||||||     |        |
| | 2019 ................................................... 2026          |        |
| | -- Hacker News   -- arXiv   -- Hugging Face                            |        |
| +------------------------------------------------------------------------+        |
| the last week is not complete yet · matching topics · example posts               |
+-----------------------------------------------------------------------------------+
```

Screenshot: [ms4_03_explore.png](evidence/screenshots/ms4_03_explore.png) ·
API: `GET /api/posts/search?q=` (weekly mention curve of any term over every warehouse post, plus matching
topics and example posts). Works for terms the topic model did not turn into a topic; the Search evidence page
links here for "how often does this come up over time".

## 6. Assistant (MS4)

```text
+-----------------------------------------------------------------------------------+
| any page (floating button bottom right opens the panel)                           |
|                    +-- ResearchPulse assistant ---------------------------------+ |
|                    | asks the trend data and the paper base    [New chat] [x]   | |
|                    |             [ Which topic is growing fastest this week? ]  | |
|                    | * Checking the current trend ranking      <- tool steps,   | |
|                    | * Opening topic 183                          streamed live | |
|                    | * Searching papers for "explainable AI"                    | |
|                    | +-- card ------------------------------------------+       | |
|                    | | #1 topic · P(grow) 92%                           |       | |
|                    | | #2 topic · P(grow) 92%   [Open in Explore ->]    |       | |
|                    | +--------------------------------------------------+       | |
|                    | answer grounded in the tool results,                       | |
|                    | with paper citations [1] [2] [3]                           | |
|                    | [ Ask a question...                     ]  [ Send ]        | |
|                    +------------------------------------------------------------+ |
|                                                                      ( bot icon ) |
+-----------------------------------------------------------------------------------+
```

Screenshots: [ms4_04_assistant.png](evidence/screenshots/ms4_04_assistant.png) (trend question, tool steps and
topic cards) · [ms4_05_assistant_tools_and_card.png](evidence/screenshots/ms4_05_assistant_tools_and_card.png)
(term question with an inline trend chart and an *Open in Explore* link) ·
[ms4_06_assistant_answer_cited.png](evidence/screenshots/ms4_06_assistant_answer_cited.png) (final answer
citing topics and papers) ·
API: `POST /api/chat` (Server-Sent Events from a tool-using agent: `meta`, `tool`, `card`, `text`, `done`). The
agent looks things up in the same data the pages use (trend ranking, topic detail, post search, paper search),
and each lookup is shown as a step before the answer.

## What MS2 refines

| Area | MS2 design | Why |
|---|---|---|
| Ranking | cards are ranked by the LSTM probability P(grow); the rule score is shown next to it, and the header names the model that produced the ranking | the LSTM beat every baseline in the backtest ([experiments.md](experiments.md)) |
| Traceability | the snapshot ID and model version are shown on every screen | ties what users see to an exact data version |
| Why is it rising? | evidence retrieved from 31,090 NeurIPS / ICML / ICLR papers, with similarity scores; optional LLM explanation grounded in that evidence | explanations should cite real papers, not only keywords |
| Growth curve | split by source (discussion vs papers) | shows whether a topic is driven by papers, by community discussion, or both |
| Search evidence | new page that runs the RAG retrieval directly | lets users (and us) check retrieval quality |

Placeholders in MS2: the forecast horizon is fixed at 1 week, research areas are assigned by keyword rules,
the watchlist is in memory, and the "why is it rising" text is a template unless `GEMINI_API_KEY` is set.
Planned for MS3: 7 / 14 / 30-day horizons, an embedding-based research-area classifier, a per-user
watchlist and LLM explanations deployed on Cloud Run ([TODO.md](../TODO.md)).

## What MS4 adds

| Area | MS4 design | Why |
|---|---|---|
| Explore a term | weekly mention curve for any term, split by source, with exact + semantic matching | lets users check a term even when the topic model did not make it a topic |
| Assistant | chat panel on every page; a tool-using agent streams its steps, cards (topics, trend charts) and an answer with citations | one place to ask questions across trends and papers, while showing which data the answer used |
| Watchlist | read-only on the public deployment (`WATCHLIST_WRITE` off); writable in local docker-compose | the in-memory set would otherwise be shared and edited by every visitor |
