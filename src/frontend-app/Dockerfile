# ResearchPulse – frontend (static HTML/JS served by nginx, proxies /api to the api container)
#
# No build step: the UI is three plain files (no Node / React bundling), so the image is just the official
# nginx image plus our files and config (a few tens of MB). Build context is the repo root
# (docker-compose.yml: build.context ".", dockerfile src/frontend-app/Dockerfile), hence the src/... paths.

# Small official base image (Alpine Linux); pinned minor version so rebuilds are reproducible.
FROM nginx:1.27-alpine

# Replace nginx's default site with ours: serve the static files and reverse-proxy the API (see nginx.conf).
COPY src/frontend-app/nginx.conf /etc/nginx/conf.d/default.conf

# The UI itself, into nginx's web root:
#   index.html  page layout
#   app.js      calls the API (/api/...) and draws the trends table, topic detail, growth curve and evidence
#   styles.css  styling
COPY src/frontend-app/index.html src/frontend-app/app.js src/frontend-app/styles.css /usr/share/nginx/html/

# nginx listens on 80 inside the container. EXPOSE is documentation only; the host port is opened by
# docker-compose.yml (ports: "${FRONTEND_PORT:-8080}:80"), so the app is at http://<host>:8080.
EXPOSE 80
# No CMD needed: the nginx base image already starts nginx in the foreground.
