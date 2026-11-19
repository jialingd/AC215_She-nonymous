// ESLint (flat config) for the frontend: `just lint` locally, the lint job in CI.
// app.js is a classic browser script (no bundler, no modules), so it gets the browser globals;
// the Playwright tests (e2e/) and playwright.config.mjs are Node ES modules.
import js from "@eslint/js";
import globals from "globals";

export default [
  { ignores: ["node_modules/**", "playwright-report/**", "test-results/**"] },
  js.configs.recommended,
  {
    files: ["**/*.js"],
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "script",
      globals: { ...globals.browser },
    },
    rules: {
      // functions called from inline onclick= handlers in index.html look unused to ESLint
      "no-unused-vars": "warn",
    },
  },
  {
    files: ["e2e/**/*.mjs", "*.config.mjs"],
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
      globals: { ...globals.node },
    },
  },
];
