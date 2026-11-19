#!/usr/bin/env bash
# Frontend end-to-end tests: the real api (uvicorn) serves the tiny test snapshot, the real frontend image (nginx)
# proxies /api to it, and Playwright drives Chromium through the screens like a user.
#
#   browser (Playwright) -> frontend container :E2E_APP_PORT (nginx) -> api :E2E_API_PORT (uvicorn) -> test snapshot
#
# Same steps locally (`just e2e`) and in CI (job e2e in .github/workflows/ci.yml). Needs uv, docker and Node 20.
# No bucket, ChromaDB or Gemini: the snapshot has an empty knowledge base, so /explain returns the template answer.
# Ports default to 18000 / 18080 so a stack started with `just run` (8000 / 8080) can keep running.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${E2E_DATA:-/tmp/rp-e2e-data}
API_PORT=${E2E_API_PORT:-18000}
APP_PORT=${E2E_APP_PORT:-18080}
IMAGE=researchpulse/frontend:e2e
CONTAINER=rp-frontend-e2e
API_LOG="$(dirname "$DATA")/rp-e2e-api.log"
API_PID=""

cleanup() {
  status=$?
  if [ "$status" -ne 0 ]; then
    echo "== e2e failed: last api log lines ($API_LOG)"; tail -n 40 "$API_LOG" 2>/dev/null || true
    echo "== frontend container log"; docker logs "$CONTAINER" 2>&1 | tail -n 20 || true
  fi
  [ -n "$API_PID" ] && kill "$API_PID" 2>/dev/null || true
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT

wait_for() {  # wait_for <url> <name>: up to 90 s
  for _ in $(seq 1 90); do curl -sf "$1" >/dev/null && return 0; sleep 1; done
  echo "$2 did not answer on $1" >&2; return 1
}

echo "== 1/4 test snapshot -> $DATA"
rm -rf "$DATA"
(cd src/api-service && uv run --locked --with pytest python tests/e2e_fixture.py "$DATA")

echo "== 2/4 api on :$API_PORT"
# 0.0.0.0: the frontend container reaches the api through host.docker.internal, not through loopback
(cd src/api-service && env -u DATA_BUCKET -u CHROMA_HOST -u GEMINI_API_KEY -u GOOGLE_CLOUD_PROJECT \
  DATA_ROOT="$DATA" WATCHLIST_WRITE=true \
  uv run --locked uvicorn api.main:app --host 0.0.0.0 --port "$API_PORT") >"$API_LOG" 2>&1 &
API_PID=$!
wait_for "http://localhost:$API_PORT/health" api

echo "== 3/4 frontend image -> :$APP_PORT"
docker build -q -f src/frontend-app/Dockerfile -t "$IMAGE" . >/dev/null
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER" -p "$APP_PORT:8080" --add-host=host.docker.internal:host-gateway \
  -e PORT=8080 -e API_UPSTREAM="http://host.docker.internal:$API_PORT" "$IMAGE" >/dev/null
wait_for "http://localhost:$APP_PORT/health" "frontend -> api proxy"

echo "== 4/4 Playwright"
cd src/frontend-app
npm install --no-audit --no-fund --silent
if [ -n "${CI:-}" ]; then npx playwright install --with-deps chromium; else npx playwright install chromium; fi
E2E_BASE_URL="http://localhost:$APP_PORT" npx playwright test "$@"
