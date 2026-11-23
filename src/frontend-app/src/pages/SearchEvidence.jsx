// Evidence search in the paper knowledge base (NeurIPS / ICML / ICLR): query -> embedding -> ChromaDB top-k,
// the retrieval step the LLM explanation uses (/api/search).
import { useCallback, useEffect, useState } from "react";
import { get, qs } from "../api.js";
import { Post } from "../components/Common.jsx";
import { load, save } from "../lib/session.js";

const DEFAULT_Q = "Which new methods are people using to scale inference-time reasoning?";

export default function SearchEvidence() {
  const [q, setQ] = useState(() => load("q", DEFAULT_Q));
  const [res, setRes] = useState({ loading: false });

  const run = useCallback(async (query) => {
    save("q", query);
    setRes({ loading: true });
    try {
      setRes({ data: await get(`/api/search?${qs({ q: query, k: 8 })}`) });
    } catch (error) {
      setRes({ error });
    }
  }, []);

  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => { run(q); }, []); // search once with the remembered query when the screen opens

  return (
    <>
      <h1>Search evidence</h1>
      <div className="muted">Searches the conference-paper knowledge base. To see how often a term comes up in the
        daily posts over time, use <a href="#/explore">Explore a term</a>.</div>
      <form className="filters" onSubmit={(e) => { e.preventDefault(); run(q); }}>
        <input id="q" type="text" className="grow" value={q} onChange={(e) => setQ(e.target.value)} />
        <button id="go" type="submit">Search</button>
      </form>
      <div id="res">
        {res.loading && <p className="muted">Searching…</p>}
        {res.error && <p className="err">{res.error.message}</p>}
        {res.data && (res.data.results.length
          ? <div className="card">{res.data.results.map((p, i) => <Post key={i} p={p} />)}</div>
          : <p className="muted">No papers found (is the knowledge base empty?).</p>)}
      </div>
    </>
  );
}
