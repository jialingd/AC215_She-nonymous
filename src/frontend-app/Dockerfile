# ResearchPulse – frontend (static HTML/JS served by nginx, proxies /api to the api service)
#
# No build step: the UI is three plain files (no Node / React bundling), so the image is just the official
# nginx image plus our files and config (a few tens of MB). Build context is the repo root
# (docker-compose.yml: build.context ".", dockerfile src/frontend-app/Dockerfile), hence the src/... paths.
# The same image runs under docker compose (upstream api:8000, port 80) and on Cloud Run (upstream = the api
# service's https URL, port 8080): both are environment variables, see nginx.conf.template.

# Small official base image (Alpine Linux); pinned minor version so rebuilds are reproducible.
FROM nginx:1.27-alpine

# Site config as a template: the image's entrypoint runs envsubst on /etc/nginx/templates/*.template and
# writes /etc/nginx/conf.d/default.conf before nginx starts (the stock default.conf is replaced by it).
COPY src/frontend-app/nginx.conf.template /etc/nginx/templates/default.conf.template

# Defaults for docker compose / a plain `docker run`. Cloud Run overrides PORT (always 8080) and the deploy
# script sets API_UPSTREAM to the api service URL (scripts/deploy_frontend.sh).
ENV PORT=80 \
    API_UPSTREAM=http://api:8000

# The UI itself, into nginx's web root:
#   index.html  page layout
#   app.js      calls the API (/api/...) and draws the trends table, topic detail, growth curve and evidence
#   styles.css  styling
COPY src/frontend-app/index.html src/frontend-app/app.js src/frontend-app/styles.css /usr/share/nginx/html/

# nginx listens on $PORT inside the container (80 by default). EXPOSE is documentation only; the host port is
# opened by docker-compose.yml (ports: "${FRONTEND_PORT:-8080}:80"), so the app is at http://<host>:8080.
EXPOSE 80
# No CMD needed: the nginx base image already starts nginx in the foreground.
