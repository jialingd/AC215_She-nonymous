// Screen 3: "For you" (called "Researcher view" until 2026-12-12; the route is still #/researcher) - the same topics re-ranked for a persona, plus a watchlist (stored in the api), and on
// its right "Hot articles": Hugging Face's trending community articles (/api/hot/hf-trending).
import { useEffect, useState } from "react";
import { get, useApi } from "../api.js";
import { Loading } from "../components/Common.jsx";
import { HotArticlesRail } from "../components/HotRail.jsx";
import LoadError from "../components/LoadError.jsx";
import TrendCard from "../components/TrendCard.jsx";
import { AREAS, inArea } from "../lib/format.js";
import { load, save } from "../lib/session.js";

export default function Researcher() {
  const [persona, setPersona] = useState(() => load("persona", "llm"));
  const [watchIds, setWatchIds] = useState(new Set());
  const { loading, error, data } = useApi(
    () => Promise.all([get("/api/trends?limit=50"), get("/api/watchlist"), get("/health")]), []);

  useEffect(() => {
    if (data) setWatchIds(new Set(data[1].topic_ids));
  }, [data]);

  if (loading) return <Loading />;
  if (error) return <LoadError error={error} />;

  const [trends, , health] = data;
  const writable = health.watchlist_writable !== false; // false on the public deployment
  const toggle = async (id) => {
    if (!writable) return;
    const r = await get(`/api/watchlist/${id}`, { method: watchIds.has(id) ? "DELETE" : "POST" });
    setWatchIds(new Set(r.topic_ids));
  };
  // persona re-ranking (placeholder): topics in the persona's area first, the model's order otherwise
  const ranked = [...trends.topics]
    .map((t) => ({ ...t, _s: inArea(t, persona) ? 1 : 0 }))
    .sort((a, b) => b._s - a._s || a.rank - b.rank)
    .map((t, i) => ({ ...t, rank: i + 1 }));

  return (
    <>
      <h1>For you</h1>
      <p className="sub meta-line">Re-ranks the same topics for a research persona and keeps a watchlist.</p>
      <div className="with-rail">
        <section>
          <div className="filters">
            <label>
              Persona{" "}
              <select id="persona" value={persona} onChange={(e) => { setPersona(e.target.value); save("persona", e.target.value); }}>
                {Object.keys(AREAS).filter((a) => a !== "all").map((a) => <option key={a}>{a}</option>)}
              </select>
            </label>
            <span className="muted small">
              Watchlist: {watchIds.size} topic(s){writable ? "" : " · read-only on this deployment"}
            </span>
          </div>
          <div className="grid">
            {ranked.map((t) => <TrendCard key={t.topic_id} t={t} watch={{ ids: watchIds, writable, toggle }} />)}
          </div>
        </section>
        <HotArticlesRail />
      </div>
    </>
  );
}
