// Vite builds the React app into dist/ (static files nginx serves, see Dockerfile).
// `npm run dev` serves the app with hot reload on :5173 and forwards the API paths to a running api
// (default http://localhost:8000, e.g. the one started by `just app`), like nginx does in the container.
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const api = process.env.API_UPSTREAM || "http://localhost:8000";
const proxy = Object.fromEntries(["/api", "/health", "/docs", "/openapi.json"].map((p) => [p, api]));

export default defineConfig({
  plugins: [react()],
  server: { port: 5173, proxy },
  preview: { port: 4173, proxy },
  build: {
    outDir: "dist",
    sourcemap: false,
    // separate files for the libraries: they change rarely, so browsers keep them cached across our deploys
    rollupOptions: { output: { manualChunks: { react: ["react", "react-dom", "react-router-dom"], recharts: ["recharts"] } } },
  },
  test: { include: ["src/**/*.test.{js,jsx}"], environment: "node" },
});
