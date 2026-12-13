// Motion: the few helpers behind what moves in the app. The rule of the app's motion is in styles.css ("motion");
// here: when an element has scrolled into view, blocks that rise into place, a number that counts up, and which
// papers a "[1, 3]" marker cites.
// Everything is skipped for a visitor who asked the computer for reduced motion: the final state is shown at once.
import { useEffect, useRef, useState } from "react";

export const reducedMotion = () => typeof window !== "undefined"
  && Boolean(window.matchMedia?.("(prefers-reduced-motion: reduce)").matches);

// [ref, seen]: `seen` turns true the first time a fifth of the element is inside the window, and stays true.
export function useInView() {
  const ref = useRef(null);
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const el = ref.current;
    if (!el || seen) return undefined;
    if (reducedMotion() || typeof IntersectionObserver === "undefined") {
      setSeen(true);
      return undefined;
    }
    const io = new IntersectionObserver((entries) => {
      if (entries.some((e) => e.isIntersecting)) setSeen(true);
    }, { threshold: 0.2 });
    io.observe(el);
    return () => io.disconnect();
  }, [seen]);
  return [ref, seen];
}

// Blocks that fade in and slide up the first time they scroll into view (styles.css: [data-reveal]).
// On the list screens: the cards and the items of the lists beside them. On a topic page a card can be several
// windows tall, so the things inside it are blocks of their own: the numbers under the title, the explanation,
// every paper and post, every related topic. Not the posts inside the assistant's answers (they stream in).
export const REVEAL = [
  ".card", ".rail-item", ".facts", "table.plain",
  ".trend-stats.four", ".explain", ".evidence", ".related",
  ".post:not(.evidence .post):not(.chat-card .post)",
].join(", ");
// How long a block waits when several come into view together: the n-th starts 70 ms after the one before it,
// up to 350 ms, so a row of cards arrives one after the other and a long list does not keep the visitor waiting.
export const riseWait = (n) => Math.min(Math.max(n, 0), 5) * 70;

// Watches the page for such blocks, also the ones React renders later (another screen, a list that has loaded).
// A block is marked data-reveal="wait" (invisible) as soon as it exists and "in" when it enters the window; the
// attribute is ours, React never sets or removes it. Returns a function that stops watching.
// Without IntersectionObserver, or with reduced motion, nothing is marked: every block is simply there.
export function watchReveals(selector = REVEAL) {
  if (reducedMotion() || typeof IntersectionObserver === "undefined" || typeof MutationObserver === "undefined") {
    return () => {};
  }
  const io = new IntersectionObserver((entries) => {
    let n = 0;
    for (const e of entries) {
      if (!e.isIntersecting) continue;
      e.target.style.setProperty("--rise-wait", `${riseWait(n)}ms`);
      e.target.dataset.reveal = "in";
      io.unobserve(e.target);
      n += 1;
    }
  }, { rootMargin: "0px 0px -6% 0px" });
  const adopt = (el) => {
    if (el.dataset.reveal) return;
    el.dataset.reveal = "wait";
    io.observe(el);
  };
  const scan = (node) => {
    if (node.nodeType !== 1) return;
    if (node.matches(selector)) adopt(node);
    node.querySelectorAll(selector).forEach(adopt);
  };
  scan(document.body);
  const mo = new MutationObserver((changes) => changes.forEach((c) => c.addedNodes.forEach(scan)));
  mo.observe(document.body, { childList: true, subtree: true });
  return () => {
    mo.disconnect();
    io.disconnect();
  };
}

// Fast at first, slow at the end (cubic): progress 0..1 -> 0..1.
export const easeOut = (x) => 1 - (1 - Math.min(1, Math.max(0, x))) ** 3;
// The whole number shown at `progress` of the way to `target`.
export const countAt = (target, progress) => Math.round(target * easeOut(progress));

// A whole number that counts from 0 to `target` once `run` is true (700 ms). null stays null.
export function useCountUp(target, run = true, ms = 700) {
  const still = target == null || reducedMotion();
  const [value, setValue] = useState(still ? target : 0);
  useEffect(() => {
    if (target == null || reducedMotion()) {
      setValue(target);
      return undefined;
    }
    if (!run) return undefined;
    let frame;
    const start = performance.now();
    const step = (now) => {
      const progress = (now - start) / ms;
      setValue(countAt(target, progress));
      if (progress < 1) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [target, run, ms]);
  return value;
}

// "[3]" -> [3], "[1, 3]" -> [1, 3]: the evidence items a citation marker points to.
export const citedNumbers = (marker) => (String(marker).match(/\d+/g) || []).map(Number);

// Text with [n] markers -> pieces: { text } or { text, cites: [n, ...] }, in order.
export const splitCitations = (text) => String(text ?? "").split(/(\[\d+(?:,\s*\d+)*\])/).filter(Boolean)
  .map((part) => (/^\[\d/.test(part) ? { text: part, cites: citedNumbers(part) } : { text: part }));
