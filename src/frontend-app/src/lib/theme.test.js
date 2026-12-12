import { describe, expect, it } from "vitest";
import { THEME_CHOICES, cleanChoice, resolveTheme, storedChoice } from "./theme.js";

describe("resolveTheme", () => {
  it("follows the computer's setting while the choice is system", () => {
    expect(resolveTheme("system", true)).toBe("dark");
    expect(resolveTheme("system", false)).toBe("light");
  });
  it("an explicit choice wins over the computer's setting", () => {
    expect(resolveTheme("light", true)).toBe("light");
    expect(resolveTheme("dark", false)).toBe("dark");
  });
});

describe("cleanChoice", () => {
  it("keeps the three choices and maps everything else to system", () => {
    expect(THEME_CHOICES.map(cleanChoice)).toEqual(["system", "light", "dark"]);
    expect([null, undefined, "", "blue", "DARK"].map(cleanChoice)).toEqual(Array(5).fill("system"));
  });
});

describe("storedChoice", () => {
  it("is system when there is no storage (node, or storage blocked in the browser)", () => {
    expect(storedChoice()).toBe("system");
  });
});
