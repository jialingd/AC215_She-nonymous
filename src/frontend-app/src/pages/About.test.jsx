// The four "About the data" pages (footer links), rendered to HTML from the two API answers they read.
import { renderToStaticMarkup } from "react-dom/server";
import { StaticRouter } from "react-router-dom/server";
import { describe, expect, it } from "vitest";
import { ABOUT, SECTIONS } from "./About.jsx";

const T = {
  model_version: "trends-lstm-v0.6", ranked_by: "lstm", snapshot_id: "20261201T033143Z-8e337e", asof: "2026-11-24",
  platforms: { hn: 51334, arxiv: 240000, hf: 19000, hf_article: 2900 },
};
const META = {
  trends: {
    snapshot_id: "20261201T033143Z-8e337e", created_at: "2026-12-01T04:10:00+00:00",
    metrics: { backtest: { precision_at_5: { lstm: 0.705, logreg: 0.583 }, positive_rate_test: 0.195 } },
  },
  freshness: { snapshot_age_hours: 30 },
};
const page = (key, t = T, meta = META) => {
  const Section = SECTIONS[key];
  return renderToStaticMarkup(<StaticRouter location="/about"><Section t={t} meta={meta} /></StaticRouter>);
};

describe("About pages", () => {
  it("has one page per footer link", () => {
    expect(ABOUT.map((a) => a.key)).toEqual(["model", "ranking", "snapshot", "sources"]);
    expect(Object.keys(SECTIONS)).toEqual(ABOUT.map((a) => a.key));
  });

  it("Model: version, and the backtest in plain words", () => {
    const out = page("model");
    expect(out).toContain("trends-lstm-v0.6");
    expect(out).toContain("of its top 5 topics on earlier days, 71% did grow; of all topics, 20% did");
    expect(out).toContain("2026-12-01, with the snapshot it belongs to");
  });

  it("Model: without /api/meta the rows that need it are left out, not shown empty", () => {
    const out = page("model", T, null);
    expect(out).toContain("trends-lstm-v0.6");
    expect(out).not.toContain("Checked on past data");
    expect(out).not.toContain("<dt>Trained</dt>");
  });

  it("Ranking: says which score ordered the list", () => {
    expect(page("ranking")).toContain("the model’s forecast");
    expect(page("ranking", { ...T, ranked_by: "rule_score" })).toContain("a rule-based score");
  });

  it("Snapshot: id, dates and age (hours below two days, days after)", () => {
    const out = page("snapshot");
    expect(out).toContain('<code id="snapshot-id">20261201T033143Z-8e337e</code>');
    expect(out).toContain("<dt>Data as of</dt><dd>2026-11-24</dd>");
    expect(out).toContain("<dt>Age</dt><dd>30 hours</dd>");
    expect(page("snapshot", T, { ...META, freshness: { snapshot_age_hours: 120 } })).toContain("<dd>5 days</dd>");
    expect(page("snapshot", T, null)).not.toContain("<dt>Age</dt>");
  });

  it("Snapshot: falls back to the id in /api/meta", () => {
    expect(page("snapshot", { ...T, snapshot_id: undefined })).toContain(">20261201T033143Z-8e337e</code>");
  });

  it("Sources: one row per source, largest first, with a total", () => {
    const out = page("sources");
    const order = ["arXiv", "Hacker News", "Hugging Face Daily Papers", "Hugging Face articles"].map((s) => out.indexOf(`<td>${s}</td>`));
    expect(order.every((i) => i > 0)).toBe(true);
    expect([...order].sort((a, b) => a - b)).toEqual(order);
    expect(out).toContain('<td class="r">240,000</td>');
    expect(out).toContain("<b>313,234</b>");
  });

  it("Sources: an unknown source code is shown as it is", () => {
    expect(page("sources", { ...T, platforms: { reddit: 3 } })).toContain("<td>reddit</td>");
  });
});
