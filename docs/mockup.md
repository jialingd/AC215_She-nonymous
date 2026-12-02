# App mock-up (MS2)

These wireframes refine the MS1 mock-up after building the app against the real pipeline. Every screen below
is implemented in [`src/frontend-app/`](../src/frontend-app/README.md) and calls the FastAPI backend in
[`src/api-service/`](../src/api-service/README.md). Screenshots of the running app are linked under each wireframe.

All screens share one top bar: **ResearchPulse** · Emerging trends · Researcher view · Search evidence, with the
data snapshot ID on the right, so every view can be traced to an exact data version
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
topics in the persona's area come first, otherwise the model's order is kept; the watchlist is kept in the API
process for now.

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
