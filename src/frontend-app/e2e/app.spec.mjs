// Frontend end-to-end tests: a real browser against the frontend container, which proxies /api to the real api.
// The api serves the tiny test snapshot (src/api-service/tests/conftest.py, write_snapshot), so labels and ids are
// read from the api instead of being hard-coded here. Error, empty and loading states are produced by intercepting
// one api call in the browser (page.route); everything else goes to the real api.
import { test, expect } from "@playwright/test";

async function rankedTopics(request) {
  const r = await request.get("/api/trends?limit=50");
  expect(r.ok()).toBeTruthy();
  const topics = (await r.json()).topics;
  expect(topics.length).toBeGreaterThan(0);
  return topics;
}

test("dashboard shows the ranked topics served by the api", async ({ page, request }) => {
  const topics = await rankedTopics(request);
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Emerging AI/ML research trends");
  await expect(page.locator(".grid .card")).toHaveCount(topics.length);
  await expect(page.locator(".grid .card h3 a").first()).toHaveText(topics[0].label);
  await expect(page.locator("#dataver")).toContainText("data snapshot");
});

test("user flow: dashboard -> topic detail -> explanation -> back to the dashboard", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.goto("/");
  await page.locator(".grid .card h3 a").first().click();

  await expect(page).toHaveURL(new RegExp(`#/topic/${top.topic_id}$`));
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(top.label);
  await expect(page.getByRole("heading", { name: "Growth curve" })).toBeVisible();
  // the explanation is fetched after the page is rendered and replaces the placeholder
  await expect(page.locator(".explain")).toBeVisible({ timeout: 30_000 });
  await expect(page.locator("#explain")).toHaveCount(0);

  await page.getByRole("link", { name: /^←/ }).click();
  await expect(page).toHaveURL(/#\/$/);
  await expect(page.locator(".grid .card").first()).toBeVisible();
});

test("navigation: researcher view and evidence search", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "Researcher view" }).click();
  await expect(page).toHaveURL(/#\/researcher$/);
  await expect(page.locator('nav a[href="#/researcher"]')).toHaveClass(/active/);
  await expect(page.locator(".grid .card").first()).toBeVisible();

  await page.getByRole("link", { name: "Search evidence" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Search evidence");
  await page.locator("#q").fill("diffusion language models");
  await page.locator("#go").click();
  await expect(page.locator("#res")).not.toContainText("Searching", { timeout: 30_000 });
  await expect(page.locator("#res .err")).toHaveCount(0);
});

test("loading state: placeholder while the explanation is being fetched", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.route("**/api/topics/*/explain**", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 1500));
    await route.continue();
  });
  await page.goto(`/#/topic/${top.topic_id}`);
  await expect(page.locator("#explain")).toHaveText("Retrieving evidence…");
  await expect(page.locator(".explain")).toBeVisible({ timeout: 30_000 });
});

test("error state: the dashboard shows a message when the api fails", async ({ page }) => {
  await page.route("**/api/trends**", (route) => route.fulfill({ status: 500, body: "pipeline not finished" }));
  await page.goto("/");
  await expect(page.locator("#app .err")).toContainText("Could not load data: 500");
});

test("error state: the topic page stays usable when the explanation fails", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.route("**/api/topics/*/explain**", (route) => route.fulfill({ status: 503, body: "LLM down" }));
  await page.goto(`/#/topic/${top.topic_id}`);
  await expect(page.locator("#explain .err")).toContainText("explanation unavailable");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(top.label);
});

test("empty state: no topics to show", async ({ page }) => {
  await page.route("**/api/trends**", (route) =>
    route.fulfill({ json: { asof: "2026-11-01", ranked_by: "lstm", topics: [], platforms: {} } }),
  );
  await page.goto("/");
  await expect(page.getByText("No topics in this area.")).toBeVisible();
});
