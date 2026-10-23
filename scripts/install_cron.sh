#!/usr/bin/env bash
# Install (or update) the nightly cron job on the VM: every night, run the pipeline (`just pipeline`).
# The HN collector is incremental, so each night it only fetches the day that has just become 30 days
# old; the other stages then rebuild topics, trends and the RAG index on the updated data.
#
#   just schedule                 # default 03:30 UTC = 23:30 New York (EDT) / 22:30 (EST)
#   CRON_TIME="0 4 * * *" just schedule
#   crontab -l                    # check;  crontab -e  to edit / remove
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
JUST="$(command -v just || true)"
[ -n "$JUST" ] || { echo "just is not installed (sudo apt-get install -y just)"; exit 1; }
CRON_TIME="${CRON_TIME:-30 3 * * *}"
TAG="# researchpulse-nightly"
# cron starts jobs with a minimal PATH and in the home directory, so the line cd's into the repo and sets PATH
# explicitly (docker, just). The job runs as the user who installed it (needs to be in the docker group) and picks
# up .env / secrets/ from the repo exactly like a manual `just pipeline`. The trailing tag is a crontab comment
# that identifies our line: re-running this script replaces it (grep -v) instead of adding a duplicate.
LINE="$CRON_TIME cd $ROOT && PATH=/usr/local/bin:/usr/bin:/bin:$(dirname "$JUST") $JUST pipeline >> $ROOT/data/logs/cron.log 2>&1 $TAG"
mkdir -p "$ROOT/data/logs"
( crontab -l 2>/dev/null | grep -v "$TAG" || true; echo "$LINE" ) | crontab -
echo "installed:"; crontab -l | grep "$TAG"
echo "logs: $ROOT/data/logs/cron.log"
