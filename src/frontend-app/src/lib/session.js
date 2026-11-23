// Small per-tab memory (sessionStorage): chosen filter, persona, last query, the list a topic was opened from.
// Wrapped in try/catch: storage can be blocked (private mode, strict cookie settings); the app still works.
export const load = (key, fallback) => {
  try {
    return sessionStorage.getItem(key) ?? fallback;
  } catch {
    return fallback;
  }
};

export const save = (key, value) => {
  try {
    sessionStorage.setItem(key, value);
  } catch {
    /* not persisted: fine */
  }
};

// The list screens a topic page can be opened from; its back link returns there and the nav keeps that tab active.
export const LIST_SCREENS = {
  "/": "all trends",
  "/researcher": "researcher view",
  "/search": "search evidence",
  "/explore": "explore a term",
};
export const lastList = () => {
  const v = load("lastList", "/");
  return v in LIST_SCREENS ? v : "/";
};
