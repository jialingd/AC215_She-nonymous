// App shell: header with navigation (defined once), the current screen, footer.
// Hash routing (#/topic/3): the part after # never reaches the server, so nginx only ever serves index.html and
// the built assets, and old links of the MS3 app keep working.
import { useEffect, useState } from "react";
import { Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import { get } from "./api.js";
import ChatWidget from "./chat/ChatWidget.jsx";
import { LIST_SCREENS, lastList, save } from "./lib/session.js";
import { THEME_CHOICES, useTheme } from "./lib/theme.js";
import Dashboard from "./pages/Dashboard.jsx";
import Explore from "./pages/Explore.jsx";
import Researcher from "./pages/Researcher.jsx";
import SearchEvidence from "./pages/SearchEvidence.jsx";
import TopicDetail from "./pages/TopicDetail.jsx";

const NAV = [
  { to: "/", label: "Emerging trends" },
  { to: "/explore", label: "Explore a term" },
  { to: "/researcher", label: "Researcher view" },
  { to: "/search", label: "Search evidence" },
];

// The screens without a list on the right keep the narrower text column.
const NARROW = ["/explore", "/search", "/topic"];

// System (follow the computer's light / dark setting, the default) / Light / Dark; kept in this browser.
function ThemeSwitch() {
  const [choice, setChoice] = useTheme();
  return (
    <div className="theme-switch" role="group" aria-label="Color theme">
      {THEME_CHOICES.map((c) => (
        <button key={c} type="button" id={`theme-${c}`} aria-pressed={choice === c} onClick={() => setChoice(c)}>
          {c}
        </button>
      ))}
    </div>
  );
}

export default function App() {
  const { pathname } = useLocation();
  const [snapshot, setSnapshot] = useState(null);
  const wide = !NARROW.some((p) => pathname.startsWith(p));

  if (pathname in LIST_SCREENS) save("lastList", pathname);
  // a topic page highlights the tab it was opened from, not always the dashboard
  const current = pathname.startsWith("/topic") ? lastList() : pathname;

  // header: which trends snapshot the API serves right now (the API picks up new pipeline runs by itself)
  useEffect(() => {
    get("/health").then((h) => setSnapshot(h.trends_snapshot || "–")).catch(() => {});
  }, []);

  return (
    <>
      <header className="top">
        <Link className="brand" to="/">ResearchPulse</Link>
        <nav>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end className={() => (current === n.to ? "active" : undefined)}>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <span id="dataver" className="muted">{snapshot ? `data snapshot ${snapshot}` : ""}</span>
        <ThemeSwitch />
      </header>
      <main id="app" className={wide ? "wide" : undefined}>
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/topic/:id" element={<TopicDetail />} />
          <Route path="/researcher" element={<Researcher />} />
          <Route path="/search" element={<SearchEvidence />} />
          <Route path="/explore" element={<Explore />} />
          <Route path="*" element={<Dashboard />} />
        </Routes>
      </main>
      <footer className="muted small">
        ResearchPulse · data from the latest pipeline snapshot ·{" "}
        <a href="/api/meta" target="_blank" rel="noreferrer">data versions</a> ·{" "}
        <a href="/docs" target="_blank" rel="noreferrer">API docs</a>
      </footer>
      <ChatWidget />
    </>
  );
}
