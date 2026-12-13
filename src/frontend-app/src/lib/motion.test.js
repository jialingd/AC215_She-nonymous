// The pure parts of lib/motion.js (the hooks need a browser: e2e/app.spec.mjs covers what a visitor sees move).
import { describe, expect, it } from "vitest";
import { REVEAL, citedNumbers, countAt, easeOut, reducedMotion, riseWait, splitCitations, watchReveals } from "./motion.js";

describe("easeOut", () => {
  it("starts at 0, ends at 1 and is ahead of linear in between", () => {
    expect(easeOut(0)).toBe(0);
    expect(easeOut(1)).toBe(1);
    expect(easeOut(0.5)).toBeCloseTo(0.875);
    expect(easeOut(0.25)).toBeGreaterThan(0.25);
  });
  it("never leaves 0..1, whatever the clock says", () => {
    expect(easeOut(-3)).toBe(0);
    expect(easeOut(1.7)).toBe(1);
  });
});

describe("countAt", () => {
  it("counts whole numbers from 0 to the target and stops there", () => {
    expect(countAt(95, 0)).toBe(0);
    expect(countAt(95, 0.5)).toBe(83);
    expect(countAt(95, 1)).toBe(95);
    expect(countAt(95, 2)).toBe(95);   // a late animation frame does not overshoot
    expect(countAt(0, 0.4)).toBe(0);
  });
  it("only goes up", () => {
    const steps = Array.from({ length: 21 }, (_, i) => countAt(72, i / 20));
    expect([...steps].sort((a, b) => a - b)).toEqual(steps);
  });
});

describe("citations", () => {
  it("reads the numbers of a marker", () => {
    expect(citedNumbers("[3]")).toEqual([3]);
    expect(citedNumbers("[1, 3]")).toEqual([1, 3]);
    expect(citedNumbers("[12,4]")).toEqual([12, 4]);
    expect(citedNumbers("no marker")).toEqual([]);
  });
  it("splits an explanation into text and markers, in order, losing nothing", () => {
    const text = "Distillation transfers knowledge [3]. Scaling laws [4], pairs [1, 2].";
    const parts = splitCitations(text);
    expect(parts.map((p) => p.text).join("")).toBe(text);
    expect(parts.filter((p) => p.cites).map((p) => p.cites)).toEqual([[3], [4], [1, 2]]);
    expect(parts[0]).toEqual({ text: "Distillation transfers knowledge " });
  });
  it("leaves other brackets alone", () => {
    expect(splitCitations("an array [a, b] and a year [2026a]").some((p) => p.cites)).toBe(false);
    expect(splitCitations("")).toEqual([]);
    expect(splitCitations(null)).toEqual([]);
  });
});

describe("reducedMotion", () => {
  it("is false where there is no window (tests, server rendering)", () => {
    expect(reducedMotion()).toBe(false);
  });
});

describe("blocks that rise into place", () => {
  it("blocks that arrive together follow one another, and the sixth no longer waits longer", () => {
    expect([0, 1, 2, 3].map(riseWait)).toEqual([0, 70, 140, 210]);
    expect(riseWait(5)).toBe(350);
    expect(riseWait(29)).toBe(350);   // the 30th item of a list starts with the 6th
    expect(riseWait(-1)).toBe(0);
  });
  it("names the blocks: cards and list items, and on a topic page the things inside a card", () => {
    const blocks = REVEAL.split(", ");
    expect(blocks).toEqual(expect.arrayContaining([".card", ".rail-item", ".facts", "table.plain", ".explain", ".evidence", ".related"]));
    // a paper under the explanation is one block (its wrapper), and the assistant's cards are left alone
    expect(blocks.filter((b) => b.startsWith(".post"))).toEqual([".post:not(.evidence .post):not(.chat-card .post)"]);
  });
  it("does nothing, and can be stopped, where the browser cannot watch the page (tests, old browsers)", () => {
    const stop = watchReveals();
    expect(typeof stop).toBe("function");
    expect(() => stop()).not.toThrow();
  });
});
