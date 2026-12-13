// App shell: header with navigation (defined once), the current screen, footer.
// Hash routing (#/topic/3): the part after # never reaches the server, so nginx only ever serves index.html and
// the built assets, and old links of the MS3 app keep working.
import { useEffect } from "react";
import { Link, NavLink, Route, Routes, useLocation } from "react-router-dom";
import ChatWidget from "./chat/ChatWidget.jsx";
import { watchReveals } from "./lib/motion.js";
import { LIST_SCREENS, lastList, save } from "./lib/session.js";
import { THEME_CHOICES, useTheme } from "./lib/theme.js";
import About, { ABOUT } from "./pages/About.jsx";
import Dashboard from "./pages/Dashboard.jsx";
import Explore from "./pages/Explore.jsx";
import Researcher from "./pages/Researcher.jsx";
import SearchEvidence from "./pages/SearchEvidence.jsx";
import TopicDetail from "./pages/TopicDetail.jsx";

const NAV = [
  { to: "/", label: "Emerging trends" },
  { to: "/explore", label: "Explore a term" },
  { to: "/researcher", label: "For you" },  // the route keeps its old name: existing links still work
  { to: "/search", label: "Search evidence" },
];

// The screens without a list on the right keep the narrower text column.
const NARROW = ["/explore", "/search", "/topic", "/about"];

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
  const wide = !NARROW.some((p) => pathname.startsWith(p));
  // blocks (cards, list items, tables) fade in and slide up the first time they scroll into view
  useEffect(() => watchReveals(), []);

  if (pathname in LIST_SCREENS) save("lastList", pathname);
  // a topic page highlights the tab it was opened from, not always the dashboard
  const current = pathname.startsWith("/topic") ? lastList() : pathname;

  return (
    <>
      <header className="top">
        <Link className="brand" to="/">
          ResearchPulse
          {/* the pulse under the name: drawn once when the app opens and again when the name is pointed at */}
          <span className="brand-pulse" aria-hidden="true">
            <svg viewBox="0 0 160 12" preserveAspectRatio="none"><path d="M0 8 H58 l6 -7 l7 10 l6 -8 l5 5 H160" /></svg>
          </span>
        </Link>
        <nav>
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end className={() => (current === n.to ? "active" : undefined)}>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <ThemeSwitch />
      </header>
      <main id="app" className={wide ? "wide" : undefined}>
        {/* a new key per screen: the screen is a new element, so it fades in (styles.css, .page) */}
        <div key={pathname} className="page">
          <Routes>
            <Route path="/" element={<Dashboard />} />
            <Route path="/topic/:id" element={<TopicDetail />} />
            <Route path="/researcher" element={<Researcher />} />
            <Route path="/search" element={<SearchEvidence />} />
            <Route path="/explore" element={<Explore />} />
            <Route path="/about/:section" element={<About />} />
            <Route path="*" element={<Dashboard />} />
          </Routes>
        </div>
      </main>
      {/* Footer: where the numbers come from. Model / Ranking / Snapshot / Sources open a page that explains the item
          and shows its current value (pages/About.jsx); all links open in a new tab and look like the footer text. */}
      <footer className="small">
        <span>ResearchPulse</span>
        {ABOUT.map((a) => (
          <a key={a.key} id={`about-${a.key}`} href={`#/about/${a.key}`} target="_blank" rel="noreferrer">{a.name}</a>
        ))}
        <a href="/api/meta" target="_blank" rel="noreferrer">Data versions</a>
        <a href="/docs" target="_blank" rel="noreferrer">API docs</a>
      </footer>
      <ChatWidget />
    </>
  );
}
