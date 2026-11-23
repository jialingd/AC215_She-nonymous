// ESLint (flat config) for the frontend: `just lint` locally, the lint job in CI.
// src/ is the React app (ES modules + JSX, browser globals); the Playwright tests (e2e/) and the config files are
// Node ES modules.
import js from "@eslint/js";
import react from "eslint-plugin-react";
import reactHooks from "eslint-plugin-react-hooks";
import globals from "globals";

export default [
  { ignores: ["node_modules/**", "dist/**", "playwright-report/**", "test-results/**"] },
  js.configs.recommended,
  {
    files: ["src/**/*.{js,jsx}"],
    languageOptions: {
      ecmaVersion: "latest",
      sourceType: "module",
      globals: { ...globals.browser },
      parserOptions: { ecmaFeatures: { jsx: true } },
    },
    plugins: { react, "react-hooks": reactHooks },
    settings: { react: { version: "18.3" } },
    rules: {
      ...react.configs.recommended.rules,
      ...react.configs["jsx-runtime"].rules, // React 17+ JSX transform: no `import React` needed
      ...reactHooks.configs.recommended.rules,
      "react/prop-types": "off", // plain JS project, no PropTypes
      "no-unused-vars": "warn",
    },
  },
  {
    files: ["e2e/**/*.mjs", "*.config.mjs"],
    languageOptions: { ecmaVersion: "latest", sourceType: "module", globals: { ...globals.node } },
  },
];
