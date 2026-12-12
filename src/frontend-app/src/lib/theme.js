// Light / dark theme. The visitor chooses "system" (default: follow the computer's setting), "light" or "dark" with
// the switch in the header; the choice is kept in this browser (localStorage "rp-theme"). The colours themselves are
// CSS variables in styles.css, selected by <html data-theme="light" | "dark">. index.html sets that attribute once
// before the first paint with the same rule as resolveTheme(), so the page never flashes the wrong theme.
import { useEffect, useState } from "react";

export const THEME_CHOICES = ["system", "light", "dark"];
const KEY = "rp-theme";
const QUERY = "(prefers-color-scheme: dark)";

// "system" -> what the computer is set to; an explicit choice wins.
export const resolveTheme = (choice, systemDark) => (choice === "system" ? (systemDark ? "dark" : "light") : choice);

// Anything else than a known choice (nothing stored, an old value, a blocked storage) means "system".
export const cleanChoice = (value) => (THEME_CHOICES.includes(value) ? value : "system");

export function storedChoice() {
  try {
    return cleanChoice(localStorage.getItem(KEY));
  } catch {
    return "system"; // storage blocked (private mode): follow the system, nothing is remembered
  }
}

function storeChoice(choice) {
  try {
    if (choice === "system") localStorage.removeItem(KEY);
    else localStorage.setItem(KEY, choice);
  } catch {
    /* not persisted: the choice still holds until the page is closed */
  }
}

const systemQuery = () => (typeof window !== "undefined" && window.matchMedia ? window.matchMedia(QUERY) : null);

// [choice, setChoice]: applies the theme to <html> and, while the choice is "system", follows the computer when
// its setting changes (e.g. automatic dark mode at sunset) without a reload.
export function useTheme() {
  const [choice, setChoice] = useState(storedChoice);
  useEffect(() => {
    const mq = systemQuery();
    const apply = () => {
      document.documentElement.dataset.theme = resolveTheme(choice, Boolean(mq && mq.matches));
    };
    apply();
    storeChoice(choice);
    if (choice !== "system" || !mq) return undefined;
    mq.addEventListener("change", apply);
    return () => mq.removeEventListener("change", apply);
  }, [choice]);
  return [choice, (c) => setChoice(cleanChoice(c))];
}
