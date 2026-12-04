#!/usr/bin/env bash
# API integration tests (MS5): start the api CONTAINER on the tiny test snapshot and run tests/test_live_api.py
# against it over HTTP, i.e. the exposed REST API exactly as the frontend and other clients reach it.
#
#   bash scripts/api_integration.sh                          # builds the api image locally
#   API_IMAGE=ghcr.io/<owner>/researchpulse-api:<sha> bash scripts/api_integration.sh   # CI: the image job build pushed
#
# No bucket, ChromaDB or Gemini: the api reads only the snapshot written by tests/e2e_fixture.py.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${API_IT_DATA:-/tmp/rp-api-it-data}
PORT=${API_IT_PORT:-18100}
IMAGE=${API_IMAGE:-researchpulse/api:it}
CONTAINER=rp-api-it

cleanup() {
  status=$?
  [ "$status" -ne 0 ] && { echo "== api container log"; docker logs "$CONTAINER" 2>&1 | tail -n 60 || true; }
  docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
  exit "$status"
}
trap cleanup EXIT

echo "== 1/3 test snapshot -> $DATA"
rm -rf "$DATA"
(cd src/api-service && uv run --locked --with pytest python tests/e2e_fixture.py "$DATA")

echo "== 2/3 api container $IMAGE on :$PORT"
if [ -n "${API_IMAGE:-}" ]; then docker pull -q "$IMAGE" >/dev/null
else docker build -q -f src/api-service/Dockerfile -t "$IMAGE" . >/dev/null; fi
docker rm -f "$CONTAINER" >/dev/null 2>&1 || true
docker run -d --name "$CONTAINER" -p "$PORT:8000" -v "$DATA:/it-data" \
  -e PORT=8000 -e DATA_ROOT=/it-data -e WATCHLIST_WRITE=true "$IMAGE" >/dev/null
for _ in $(seq 1 90); do curl -sf "http://localhost:$PORT/health" >/dev/null && break; sleep 1; done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "api did not become healthy"; exit 1; }

echo "== 3/3 tests/test_live_api.py"
cd src/api-service
API_BASE_URL="http://localhost:$PORT" uv run --locked --with pytest \
  pytest -q tests/test_live_api.py --junitxml=junit-integration.xml "$@"
