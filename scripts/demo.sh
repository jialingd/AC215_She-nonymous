#!/usr/bin/env bash
# `just demo`: ResearchPulse on the bundled demo snapshot, with no GCS bucket, credentials or .env (docker-compose.demo.yml).
#
#   1. copy demo/data/ (rankings, topics, a sample of the posts) and data/kb/raw/ (the paper knowledge base) to
#      data-demo/, a git-ignored working copy, so the committed files are never modified
#   2. build the images (native platform) and start chromadb
#   3. first start only: index the papers with the rag stage (MiniLM is downloaded once from Hugging Face)
#   4. start api + frontend and wait until the api answers
#
#   just demo        start (again)          just demo-stop     stop the containers (the paper index is kept)
#   just demo-reset  stop and delete data-demo/ and the index volume (the next `just demo` rebuilds everything)
set -euo pipefail
cd "$(dirname "$0")/.."
COMPOSE=(docker compose -f docker-compose.demo.yml)
SID="$(cat demo/data/trends/LATEST)"

docker info >/dev/null 2>&1 || { echo "Docker is not running: start Docker Desktop (or the docker daemon) first"; exit 1; }
mkdir -p data-demo/kb
cp -R demo/data/. data-demo/
rm -rf data-demo/kb/raw && cp -R data/kb/raw data-demo/kb/raw

"${COMPOSE[@]}" build
"${COMPOSE[@]}" up -d chromadb
# the rag stage names its snapshot after processed/LATEST, so this is the index for the bundled snapshot
# the index lives in the Docker volume researchpulse-demo_chroma, its manifest in data-demo/rag/<sid>/
if [ ! -f "data-demo/rag/$SID/manifest.json" ] || ! docker volume inspect researchpulse-demo_chroma >/dev/null 2>&1; then
  echo "first start: indexing the 31,090 NeurIPS / ICML / ICLR papers (a few minutes) ..."
  "${COMPOSE[@]}" run --rm rag
fi
"${COMPOSE[@]}" up -d --no-deps api frontend

printf "waiting for the api"
for _ in $(seq 1 90); do
  if curl -fsS http://localhost:8000/health >/dev/null 2>&1; then
    printf "\n\nApp:      http://localhost:%s\nAPI docs: http://localhost:8000/docs\n" "${FRONTEND_PORT:-8080}"
    printf "Demo data: snapshot %s (see demo/data/README.md). Stop with: just demo-stop\n" "$SID"
    exit 0
  fi
  printf "."; sleep 2
done
echo; echo "the api did not answer within 3 minutes: docker compose -f docker-compose.demo.yml logs api"; exit 1
