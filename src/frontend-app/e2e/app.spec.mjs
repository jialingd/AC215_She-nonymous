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

// ---------------------------------------------------------------- dashboard, topic, researcher, evidence search
test("dashboard shows the ranked topics served by the api", async ({ page, request }) => {
  const topics = await rankedTopics(request);
  await page.goto("/");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Emerging AI/ML research trends");
  await expect(page.locator(".grid .card")).toHaveCount(topics.length);
  await expect(page.locator(".grid .card h3 a").first()).toHaveText(topics[0].label);
  await expect(page.locator("#asof")).toHaveText(/^as of \d{4}-\d{2}-\d{2}$/); // the only data line left on the page
  await expect(page.locator("#dataver")).toHaveCount(0);                          // no snapshot id in the header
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

test("navigation: for you and evidence search", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "For you" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("For you");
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

// ---------------------------------------------------------------- the lists on the right (/api/hot, /api/hot/hf-trending)
// The e2e snapshot has a hot.json with two discussion topics (tests/e2e_fixture.py, hot_list). The Hugging Face
// list reads huggingface.co through the api; here that one call is answered in the browser instead.
const HF_TRENDING = { source: "test", fetched_at: "2026-10-04T09:00:00Z", stale: false, articles: [
  { title: "A trending article", url: "https://huggingface.co/blog/ada/trending", author: "ada", upvotes: 40, upvotes_7d: 12,
    published_at: "2026-10-03T08:00:00.000Z" },
  { title: "Another one", url: "https://huggingface.co/blog/org/another", author: "org", upvotes: 7, upvotes_7d: 7,
    published_at: "2026-10-02T08:00:00.000Z" },
] };

test("emerging trends: hot discussion topics on the right of the cards", async ({ page, request }) => {
  const hot = await (await request.get("/api/hot?limit=30")).json();
  expect(hot.available).toBeTruthy();
  await page.goto("/");
  const rail = page.locator("#hot-rail");
  await expect(rail.getByRole("heading", { name: "Hot right now" })).toBeVisible();
  await expect(rail.locator("#hot-topics .rail-item")).toHaveCount(hot.topics.length);
  await expect(rail.locator(".rail-title").first()).toHaveText(hot.topics[0].label);
  await expect(rail.locator(".rail-rank").first()).toHaveText("01");
  // at most two lines under a topic, each a link to the story
  const first = rail.locator(".rail-item").first();
  await expect(first.locator(".rail-line")).toHaveCount(Math.min(2, hot.topics[0].stories.length + hot.topics[0].articles.length));
  const story = hot.topics[0].stories[0];
  await expect(first.getByRole("link", { name: story.title })).toHaveAttribute("href", story.url);
  await expect(first.locator(".rail-badge")).toContainText(`×${Math.round(hot.topics[0].vs_usual)} 🔥 vs usual`);
  await expect(page.locator(".grid .card").first()).toBeVisible(); // the forecast cards are beside it
  await expect(page.locator("#hf-rail")).toHaveCount(0);           // the articles list is on the For you screen
});

// The nightly list (fresh: true) tells the visitor how recent it is; the list of a trends snapshot keeps its end date.
test("emerging trends: the daily hot list says how long ago it was updated", async ({ page, request }) => {
  const hot = await (await request.get("/api/hot?limit=30")).json();
  const sub = page.locator("#hot-rail .rail-sub");
  await page.goto("/");
  await expect(sub).toHaveText(`Most discussed on Hacker News, ${hot.window_days} days up to ${hot.asof}`);
  const made = new Date(Date.now() - 3.5 * 3_600_000).toISOString();
  await page.route("**/api/hot?*", (route) => route.fulfill({ json: { ...hot, fresh: true, generated_at: made } }));
  await page.reload();
  await expect(sub).toHaveText("Most discussed on Hacker News in the last 7 days. Updated 3 hours ago.");
});

test("emerging trends: an unavailable or empty hot list stays inside its column", async ({ page }) => {
  await page.route(/\/api\/hot(\?|$)/, (route) => route.fulfill({ status: 503, body: "no hot list" }));
  await page.goto("/");
  await expect(page.locator("#hot-error")).toContainText("Hot topics unavailable: 503");
  await expect(page.locator(".grid .card").first()).toBeVisible(); // the dashboard itself is not affected

  await page.unroute(/\/api\/hot(\?|$)/);
  await page.route(/\/api\/hot(\?|$)/, (route) => route.fulfill({ json: { available: false, topics: [] } }));
  await page.reload();
  await expect(page.locator("#hot-empty")).toBeVisible();
});

test("for you: Hugging Face trending articles on the right, with the upvotes of the last 7 days", async ({ page }) => {
  await page.route("**/api/hot/hf-trending**", (route) => route.fulfill({ json: HF_TRENDING }));
  await page.goto("/#/researcher");
  const rail = page.locator("#hf-rail");
  await expect(rail.getByRole("heading", { name: "Hot articles" })).toBeVisible();
  await expect(rail.locator("#hf-trending .rail-item")).toHaveCount(2);
  await expect(rail.getByRole("link", { name: "A trending article" })).toHaveAttribute("href", "https://huggingface.co/blog/ada/trending");
  await expect(rail.locator(".rail-meta").first()).toContainText("ada · ▲12 this week · 2026-10-03");
  await expect(page.locator("#hot-rail")).toHaveCount(0);
  await expect(page.locator(".grid .card").first()).toBeVisible();
});

test("for you: no trending list (huggingface.co not reachable) is an empty state, not an error page", async ({ page }) => {
  await page.route("**/api/hot/hf-trending**", (route) =>
    route.fulfill({ json: { source: "test", fetched_at: null, stale: false, articles: [], error: "TimeoutError" } }));
  await page.goto("/#/researcher");
  await expect(page.locator("#hf-empty")).toBeVisible();
  await expect(page.locator(".grid .card").first()).toBeVisible();
});

// ---------------------------------------------------------------- footer -> "About the data" pages
test("footer: model, ranking, snapshot and sources open a page with the details in a new tab", async ({ page, request }) => {
  const trends = await (await request.get("/api/trends?limit=1")).json();
  await page.goto("/");
  const footer = page.locator("footer");
  await expect(footer.locator("a")).toHaveText(["Model", "Ranking", "Snapshot", "Sources", "Data versions", "API docs"]);
  // the links look like the footer text (grey, not underlined) until the pointer is on them
  const look = (id) => page.evaluate(
    `(() => { const s = getComputedStyle(document.querySelector("${id}")); return [s.color, s.textDecorationLine, s.cursor]; })()`);
  const footerColor = await page.evaluate(`getComputedStyle(document.querySelector("footer span")).color`);
  expect(await look("#about-model")).toEqual([footerColor, "none", "pointer"]);
  await page.locator("#about-model").hover();
  expect((await look("#about-model"))[1]).toBe("underline");

  const [tab] = await Promise.all([page.waitForEvent("popup"), page.locator("#about-snapshot").click()]);
  await expect(tab.getByRole("heading", { level: 1 })).toHaveText("Snapshot");
  await expect(tab.locator("#snapshot-id")).toHaveText(trends.snapshot_id);
  await tab.getByRole("link", { name: "Sources", exact: true }).first().click();   // the pages link to each other
  await expect(tab.getByRole("heading", { level: 1 })).toHaveText("Sources");
  await expect(tab.locator("#sources tbody tr")).toHaveCount(Object.keys(trends.platforms).length + 1); // + total
  await expect(tab.locator("#sources")).toContainText("Hacker News");
});

test("about pages: model and ranking explain the numbers on the cards", async ({ page, request }) => {
  const trends = await (await request.get("/api/trends?limit=1")).json();
  await page.goto("/#/about/model");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Model");
  await expect(page.locator(".facts")).toContainText(trends.model_version);
  await page.goto("/#/about/ranking");
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Ranking");
  await expect(page.locator(".facts")).toContainText("Likely to grow");
});

// ---------------------------------------------------------------- light / dark theme
test.describe("theme", () => {
  // evaluated in the browser (strings, so the linter does not look for browser globals in this Node file)
  const theme = (page) => page.evaluate("document.documentElement.dataset.theme");
  const background = (page) => page.evaluate("getComputedStyle(document.body).backgroundColor");

  test("follows the computer's setting by default", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "dark" });
    await page.goto("/");
    await expect(page.locator("#theme-system")).toHaveAttribute("aria-pressed", "true");
    expect(await theme(page)).toBe("dark");
    expect(await background(page)).toBe("rgb(31, 31, 31)"); // #1f1f1f
    await page.emulateMedia({ colorScheme: "light" });      // the computer switches while the page is open
    await expect.poll(() => theme(page)).toBe("light");
    expect(await background(page)).toBe("rgb(255, 255, 255)");
  });

  test("a manual choice wins over the computer's setting and is remembered", async ({ page }) => {
    await page.emulateMedia({ colorScheme: "light" });
    await page.goto("/");
    await page.locator("#theme-dark").click();
    await expect(page.locator("#theme-dark")).toHaveAttribute("aria-pressed", "true");
    expect(await theme(page)).toBe("dark");
    await page.reload();
    expect(await theme(page)).toBe("dark");                 // set before the first paint (index.html)
    await expect(page.locator("#theme-dark")).toHaveAttribute("aria-pressed", "true");
    await page.locator("#theme-system").click();            // back to following the computer
    await expect.poll(() => theme(page)).toBe("light");
  });
});

// ---------------------------------------------------------------- explore a term (/api/posts/search)
// The test snapshot has no embeddings.npy, so the api matches the exact phrase only: "VLM" is in two HN posts
// ("Show HN: tiny VLM on a phone", "VLMs at the edge"), both in the topic "small vision language models".
test("user flow: explore a term -> weekly curve -> the topic it belongs to", async ({ page }) => {
  await page.goto("/");
  await page.getByRole("link", { name: "Explore a term" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("Explore a term");

  await page.locator("#pq").fill("VLM");
  await page.locator("#pgo").click();
  await expect(page).toHaveURL(/#\/explore\?q=VLM$/);
  await expect(page.locator(".lead")).toContainText("2 matching posts", { timeout: 30_000 });
  await expect(page.getByTestId("post-trend-chart").locator("svg").first()).toBeVisible();
  await expect(page.locator("#pres .post")).toHaveCount(2);

  // switch the chart to raw counts: the legend names the sources
  await page.locator("#pmetric").selectOption("mentions");
  await expect(page.getByTestId("post-trend-chart")).toContainText("Hacker News");

  await page.getByRole("link", { name: "small vision language models" }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText("small vision language models");
  await page.getByRole("link", { name: /^←/ }).click();
  await expect(page).toHaveURL(/#\/explore$/);
});

test("explore: example chip and a term nobody mentions (empty state)", async ({ page }) => {
  await page.goto("/#/explore");
  await page.getByRole("button", { name: "decision models" }).click();
  await expect(page).toHaveURL(/q=decision\+models/);
  await expect(page.locator(".lead")).toHaveText("No posts mention “decision models”.", { timeout: 30_000 });
  await expect(page.getByTestId("post-trend-chart")).toHaveCount(0);
});

test("explore: loading and error states", async ({ page }) => {
  let fail = false;
  await page.route("**/api/posts/search**", async (route) => {
    if (fail) return route.fulfill({ status: 500, body: "index not loaded" });
    await new Promise((resolve) => setTimeout(resolve, 1500));
    return route.continue();
  });
  await page.goto("/#/explore?q=robots");
  await expect(page.locator("#pres")).toContainText("Searching posts…");
  await expect(page.locator(".lead")).toBeVisible({ timeout: 30_000 });

  fail = true;
  await page.locator("#pq").fill("policy learning");
  await page.locator("#pgo").click();
  await expect(page.locator("#pres .err")).toContainText("Search failed: 500");
});

test("explore: a query shorter than 3 characters is not sent", async ({ page }) => {
  await page.goto("/#/explore");
  await page.locator("#pq").fill("ab");
  await expect(page.locator("#pgo")).toBeDisabled();
  await expect(page.getByText("Type at least 3 characters.")).toBeVisible();
});

// ---------------------------------------------------------------- assistant (chat widget, POST /api/chat)
// The e2e api has no LLM configured, so the assistant answers in its rule-based mode: it still calls the same
// tools and streams the same events, which is what these tests check end to end through nginx.
test("assistant: open, ask about a term, see the curve card, open it in Explore", async ({ page }) => {
  await page.goto("/");
  await page.locator("#chat-toggle").click();
  const panel = page.locator("#chat-panel");
  await expect(panel).toBeVisible();

  await page.locator("#chat-input").fill("How is VLM trending?");
  await page.locator("#chat-input").press("Enter");
  await expect(panel.locator(".chat-msg.user")).toHaveText("How is VLM trending?");
  await expect(panel.locator(".chat-tool")).toContainText("Searching all posts for “VLM”");
  await expect(panel.getByTestId("chat-card-post-trend").locator("svg").first()).toBeVisible({ timeout: 30_000 });
  await expect(panel.locator(".chat-text")).toContainText("2 posts mention “VLM”");
  await expect(panel).toContainText("basic mode (no LLM)");

  await panel.getByRole("link", { name: "Open in Explore →" }).click();
  await expect(page).toHaveURL(/#\/explore\?q=VLM$/);
  await expect(page.locator(".lead")).toContainText("2 matching posts");
  await expect(panel).toBeVisible(); // the conversation stays open across pages
});

test("assistant: suggestion on the dashboard -> topic links in the answer", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.goto("/");
  await page.locator("#chat-toggle").click();
  await page.getByRole("button", { name: "What is trending this week?" }).click();
  const card = page.getByTestId("chat-card-topics");
  await expect(card).toBeVisible({ timeout: 30_000 });
  await card.getByRole("link", { name: top.label }).click();
  await expect(page.getByRole("heading", { level: 1 })).toHaveText(top.label);
});

test("assistant: on a topic page, 'why is this topic rising?' uses that topic", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.goto(`/#/topic/${top.topic_id}`);
  await page.locator("#chat-toggle").click();
  await page.getByRole("button", { name: "Why is this topic rising?" }).click();
  await expect(page.getByTestId("chat-card-topic")).toContainText(top.label, { timeout: 30_000 });
  await expect(page.locator("#chat-panel .chat-text")).toContainText(top.label);
});

test("assistant: error state with retry, and new chat clears the conversation", async ({ page }) => {
  let fail = true;
  await page.route("**/api/chat", (route) =>
    fail ? route.fulfill({ status: 503, body: "No 'trends' data yet" }) : route.continue());
  await page.goto("/");
  await page.locator("#chat-toggle").click();
  await page.locator("#chat-input").fill("How is VLM trending?");
  await page.locator("#chat-send").click();
  await expect(page.locator(".chat-error")).toContainText("Something went wrong: 503");

  fail = false;
  await page.getByRole("button", { name: "Retry" }).click();
  await expect(page.locator("#chat-panel .chat-text")).toContainText("2 posts mention", { timeout: 30_000 });
  await expect(page.locator("#chat-panel .chat-msg.user")).toHaveCount(1);

  await page.getByRole("button", { name: "New chat" }).click();
  await expect(page.locator("#chat-panel .chat-msg")).toHaveCount(0);
  await expect(page.getByRole("button", { name: "What is trending this week?" })).toBeVisible();
});

test("assistant: the answer streams in (typing indicator while waiting)", async ({ page }) => {
  await page.route("**/api/chat", async (route) => {
    await new Promise((resolve) => setTimeout(resolve, 1200));
    await route.continue();
  });
  await page.goto("/");
  await page.locator("#chat-toggle").click();
  await page.locator("#chat-input").fill("What is trending this week?");
  await page.locator("#chat-input").press("Enter");
  await expect(page.locator(".chat-typing")).toBeVisible();
  await expect(page.locator("#chat-stop")).toBeVisible();
  await expect(page.getByTestId("chat-card-topics")).toBeVisible({ timeout: 30_000 });
  await expect(page.locator("#chat-send")).toBeVisible();
});

// ---- motion (styles.css "motion", lib/motion.js): what draws itself, and what answers the visitor ----

// ---------------------------------------------------------------- phone
// Visitors who scan the QR code arrive on a phone. The assistant has to fit that screen: before, the field took the
// focus on opening, iOS zoomed the page because its text was under 16px, and the panel's right edge, its title and
// its close button ended up off screen.
test.describe("phone", () => {
  test.use({ viewport: { width: 390, height: 844 }, isMobile: true, hasTouch: true });

  test("the assistant fits the screen, with its close button and Send in view", async ({ page }) => {
    await page.goto("/");
    await page.locator("#chat-toggle").click();
    const panel = page.locator("#chat-panel");
    await expect(panel).toBeVisible();
    const inside = async (locator) => {
      const b = await locator.boundingBox();
      return b.x >= 0 && b.y >= 0 && b.x + b.width <= 390 && b.y + b.height <= 844;
    };
    for (const part of [panel, panel.locator(".chat-close"), page.locator("#chat-send"), page.locator("#chat-input")])
      expect(await inside(part)).toBe(true);
    const [p, t] = [await panel.boundingBox(), await page.locator("#chat-toggle").boundingBox()];
    expect(p.y + p.height).toBeLessThanOrEqual(t.y);              // the panel ends above its button
    expect(await page.evaluate("document.documentElement.scrollWidth")).toBe(390);
    // no zoom on iOS: every field a visitor can tap is at least 16px; and no keyboard before they tap
    await expect(page.locator("#chat-input")).toHaveCSS("font-size", "16px");
    await expect(page.locator("#chat-input")).not.toBeFocused();
    await panel.locator(".chat-close").click();
    await expect(panel).toBeHidden();
    await expect(page.locator("select").first()).toHaveCSS("font-size", "16px");
    await page.goto("/#/explore");
    await expect(page.locator("input[type=text]").first()).toHaveCSS("font-size", "16px");
  });

  test("the assistant still answers there", async ({ page }) => {
    await page.goto("/");
    await page.locator("#chat-toggle").click();
    await page.locator("#chat-input").fill("How is VLM trending?");
    await page.locator("#chat-send").click();
    await expect(page.locator("#chat-panel .chat-msg.user")).toHaveText("How is VLM trending?");
    await expect(page.locator("#chat-panel .chat-text")).toContainText("VLM", { timeout: 30_000 });
  });
});

test("assistant: with a mouse the field has the focus as soon as the panel opens", async ({ page }) => {
  await page.goto("/");
  await page.locator("#chat-toggle").click();
  await expect(page.locator("#chat-input")).toBeFocused();
});

test("motion: a card in view draws its curve and counts the forecast up to its value", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.goto("/");
  const card = page.locator(".grid .card").first();
  await expect(card).toHaveClass(/\bseen\b/);
  await expect(card.locator(".spark-wrap")).toHaveClass(/\bdrawn\b/);
  // the number ends on the api's value (it passes through smaller ones on the way)
  await expect(card.locator(".num.hot")).toHaveText(`${Math.round(100 * top.confidence)}%`);
});

test("motion: with reduced motion everything is in its final state at once", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  const card = page.locator(".grid .card").first();
  await expect(card.locator(".num.hot")).toHaveText(`${Math.round(100 * top.confidence)}%`);
  await expect(card.locator(".spark-wrap")).toHaveClass(/\bdrawn\b/);
  await expect(page.locator(".brand-pulse")).toBeHidden();
  // the curve is not clipped away, and nothing is still running
  expect(await page.evaluate("getComputedStyle(document.querySelector('.grid .card .spark-line')).clipPath")).not.toContain("100%");
  expect(await page.evaluate("document.getAnimations().length")).toBe(0);
});

test("motion: the growth curve reads out the week under the pointer", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.goto(`/#/topic/${top.topic_id}`);
  const chart = page.locator("svg.chart");
  await expect(chart).toHaveClass(/\bseen\b/);
  const key = page.locator("#chart-key");
  await expect(key).toContainText(/(weekly|daily) posts/);
  await expect(key).toContainText("arXiv papers");
  // a bar: the legend becomes that period's numbers
  await chart.locator("g .bar").last().hover();
  await expect(key.locator("b")).toHaveText(/^(week of )?\d{4}-\d{2}-\d{2}$/);
  await expect(key).toContainText(/\d+ Hacker News \/ Hugging Face/);
  await expect(key).toContainText(/\d+ arXiv papers/);
  await expect(chart.locator("g.at")).toHaveCount(1);
  // leaving the chart: the legend is back
  await page.getByRole("heading", { level: 1 }).hover();
  await expect(key.locator("b")).toHaveCount(0);
  await expect(chart.locator("g.at")).toHaveCount(0);
});

test("motion: a citation and the paper it cites light up together", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  const paper = (n) => ({ title: `Paper number ${n}`, platform: "conference", community: "NeurIPS 2025", url: `https://example.org/p${n}`,
    text: `Abstract of paper ${n}.`, similarity: 0.6 - n / 100 });
  await page.route("**/api/topics/*/explain**", (route) => route.fulfill({ json: {
    topic_id: top.topic_id, explanation: "It grows because of new methods [2]. Earlier work set the stage [1, 3].", query: "why",
    llm: "test", evidence_type: "papers", evidence: [paper(1), paper(2), paper(3)] } }));
  await page.goto(`/#/topic/${top.topic_id}`);
  await expect(page.locator(".explain .cite")).toHaveText(["[2]", "[1, 3]"]);
  await expect(page.locator(".evidence .cite-n")).toHaveText(["1", "2", "3"]);
  await expect(page.locator(".evidence.lit")).toHaveCount(0);

  // a marker -> its papers
  await page.locator(".explain .cite").nth(1).hover();
  await expect(page.locator("#evidence-1")).toHaveClass(/\blit\b/);
  await expect(page.locator("#evidence-3")).toHaveClass(/\blit\b/);
  await expect(page.locator("#evidence-2")).not.toHaveClass(/\blit\b/);
  // a paper -> its markers
  await page.locator("#evidence-2").hover();
  await expect(page.locator(".explain .cite").nth(0)).toHaveClass(/\blit\b/);
  await expect(page.locator(".explain .cite").nth(1)).not.toHaveClass(/\blit\b/);
  // keyboard: Enter on a marker goes to the paper and lights it
  await page.locator(".explain .cite").nth(0).focus();
  await page.keyboard.press("Enter");
  await expect(page.locator("#evidence-2")).toHaveClass(/\blit\b/);
  await expect(page.locator("#evidence-2")).toBeInViewport();
});


test("motion: blocks wait below the fold and rise when they scroll into view", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  await page.setViewportSize({ width: 1280, height: 360 });   // a short window: most of the topic page is below it
  await page.goto(`/#/topic/${top.topic_id}`);
  const first = page.locator(".two .card").first();
  const posts = page.locator(".two .card", { hasText: "Representative posts" });
  await expect(first).toHaveAttribute("data-reveal", /wait|in/);
  await expect(posts).toHaveAttribute("data-reveal", "wait");
  await expect(posts).toHaveCSS("opacity", "0");
  await posts.scrollIntoViewIfNeeded();
  await expect(posts).toHaveAttribute("data-reveal", "in");
  await expect(posts).toHaveCSS("opacity", "1");
  // it stays: scrolling away and back does not hide or replay it
  await page.mouse.wheel(0, -2000);
  await expect(posts).toHaveAttribute("data-reveal", "in");
});

test("motion: inside a topic page every paper, post and related topic is a block of its own", async ({ page, request }) => {
  const [top] = await rankedTopics(request);
  const paper = (n) => ({ title: `Paper number ${n}`, platform: "conference", community: "NeurIPS 2025", url: `https://example.org/p${n}`,
    text: `Abstract of paper ${n}. `.repeat(12), similarity: 0.6 - n / 100 });
  await page.route("**/api/topics/*/explain**", (route) => route.fulfill({ json: {
    topic_id: top.topic_id, explanation: "It grows [1]. And more [2], [3], [4].", query: "why", llm: "test",
    evidence_type: "papers", evidence: [paper(1), paper(2), paper(3), paper(4)] } }));
  await page.setViewportSize({ width: 1280, height: 420 });
  await page.goto(`/#/topic/${top.topic_id}`);
  await expect(page.locator(".trend-stats.four")).toHaveAttribute("data-reveal", "in");   // in the window when the page opens
  const last = page.locator("#evidence-4");
  await expect(last).toHaveAttribute("data-reveal", "wait");
  await expect(last.locator(".post")).not.toHaveAttribute("data-reveal");                // one block per paper, not two
  await last.scrollIntoViewIfNeeded();
  await expect(last).toHaveAttribute("data-reveal", "in");
  await expect(last).toHaveCSS("opacity", "1");
  const post = page.locator(".two .card", { hasText: "Representative posts" }).locator(".post").first();
  await post.scrollIntoViewIfNeeded();
  await expect(post).toHaveAttribute("data-reveal", "in");
  // the assistant's cards do not take part
  await page.locator("#chat-toggle").click();
  await expect(page.locator("#chat-panel [data-reveal]")).toHaveCount(0);
});

test("motion: every screen fades in when it opens; with reduced motion nothing waits", async ({ page }) => {
  await page.goto("/");
  await expect(page.locator(".grid .card").first()).toHaveAttribute("data-reveal", "in");
  await expect(page.locator("main .page")).toHaveCSS("animation-name", "page-in");
  await page.evaluate("document.querySelector('main .page').dataset.old = '1'");
  await page.getByRole("link", { name: "Explore a term" }).click();
  await expect(page).toHaveURL(/#\/explore/);
  await expect(page.locator("main .page")).toHaveCount(1);
  await expect(page.locator("main .page[data-old]")).toHaveCount(0);   // a new element, so the animation runs again

  await page.emulateMedia({ reducedMotion: "reduce" });
  await page.goto("/");
  await page.reload();
  await expect(page.locator(".grid .card").first()).toBeVisible();
  await expect(page.locator("[data-reveal]")).toHaveCount(0);
  await expect(page.locator("main .page")).toHaveCSS("animation-name", "none");
});
