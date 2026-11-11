#!/usr/bin/env bash
# System smoke test against the RUNNING stack (after `just run` or `just app`): the real containers, the real
# compose network, the real data snapshot. Fast (a few seconds) and read-only; it only checks that every service
# is up and returns output of the right shape. Usage: just smoke   (or: bash scripts/smoke_test.sh)
# Override the hosts with API_URL / APP_URL, e.g. API_URL=http://<vm-ip>:8000 just smoke
# SMOKE_TIMEOUT: seconds per request (default 20). Against Cloud Run use ~120 (just smoke-cloud does): a cold
# instance first downloads the snapshot (~10-30 s) and /explain then waits on retrieval + Gemini (~25-30 s).
set -uo pipefail

API_URL="${API_URL:-http://localhost:8000}"
APP_URL="${APP_URL:-http://localhost:${FRONTEND_PORT:-8080}}"
TIMEOUT="${SMOKE_TIMEOUT:-20}"
fail=0

check() {  # check <name> <url> <python expression on the parsed JSON body `j`, or "" for a non-JSON page>
  local name="$1" url="$2" expr="$3" body code
  body=$(curl -sS -m "$TIMEOUT" -w '\n%{http_code}' "$url" 2>&1) || { echo "FAIL $name: no answer from $url"; fail=1; return; }
  code="${body##*$'\n'}"; body="${body%$'\n'*}"
  if [ "$code" != "200" ]; then echo "FAIL $name: HTTP $code from $url"; fail=1; return; fi
  if [ -n "$expr" ] && ! printf '%s' "$body" | python3 -c "import json,sys; j=json.load(sys.stdin); sys.exit(0 if ($expr) else 1)"; then
    echo "FAIL $name: unexpected body from $url"; fail=1; return
  fi
  echo "ok   $name"
}

check "api health"            "$API_URL/health"                    "j['status'] == 'ok' and j['trends_snapshot']"
check "api meta"              "$API_URL/api/meta"                  "j['trends'] and j['topics']"
check "api trends (ranked)"   "$API_URL/api/trends?limit=5"        "len(j['topics']) > 0 and 'ranked_by' in j"
TOP=$(curl -sS -m "$TIMEOUT" "$API_URL/api/trends?limit=1" | python3 -c "import json,sys; print(json.load(sys.stdin)['topics'][0]['topic_id'])" 2>/dev/null)
if [ -n "$TOP" ]; then
  check "api topic detail"    "$API_URL/api/topics/$TOP"           "j['daily'] and j['topic']"
  check "api explain"         "$API_URL/api/topics/$TOP/explain"   "j['explanation']"
fi
check "api search (rag)"      "$API_URL/api/search?q=diffusion+models&k=3" "'results' in j"
check "frontend page"         "$APP_URL/"                          ""
check "frontend -> api proxy" "$APP_URL/api/trends?limit=1"        "len(j['topics']) == 1"

[ $fail -eq 0 ] && echo "smoke test passed" || { echo "smoke test FAILED (see: just logs api)"; exit 1; }
