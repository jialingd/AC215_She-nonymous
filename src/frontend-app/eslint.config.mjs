// ESLint (flat config) for the static frontend: `just lint` locally, the lint job in CI.
// app.js is a classic browser script (no bundler, no modules), so it gets the browser globals.
import js from "@eslint/js";
import globals from "globals";

export default [
  { ignores: ["node_modules/**"] },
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
];
