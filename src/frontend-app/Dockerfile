# ResearchPulse – frontend: React app (Vite) built to static files, served by nginx, which proxies /api to the api.
#
# Two stages (multi-stage build):
#   1. build  node:20 installs the npm packages and runs `vite build` -> /app/dist (index.html + hashed assets)
#   2. serve  the official nginx image with only dist/ and our config; Node and node_modules stay in stage 1,
#             so the final image is still a few tens of MB.
# Build context is the repo root (docker-compose.yml: build.context ".", dockerfile src/frontend-app/Dockerfile),
# hence the src/... paths. The same image runs under docker compose (upstream api:8000, port 80) and on Cloud Run
# (upstream = the api service's https URL, port 8080): both are environment variables, see nginx.conf.template.

# ---------------------------------------------------------------- 1. build
FROM node:20-alpine AS build
WORKDIR /app
# package files first: the npm ci layer is reused as long as the dependencies do not change;
# npm ci installs exactly the versions in package-lock.json (reproducible builds)
COPY src/frontend-app/package.json src/frontend-app/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY src/frontend-app/index.html src/frontend-app/vite.config.mjs ./
COPY src/frontend-app/src ./src
RUN npm run build

# ---------------------------------------------------------------- 2. serve
# Small official base image (Alpine Linux); pinned minor version so rebuilds are reproducible.
FROM nginx:1.27-alpine

# Site config as a template: the image's entrypoint runs envsubst on /etc/nginx/templates/*.template and
# writes /etc/nginx/conf.d/default.conf before nginx starts (the stock default.conf is replaced by it).
COPY src/frontend-app/nginx.conf.template /etc/nginx/templates/default.conf.template

# Defaults for docker compose / a plain `docker run`. Cloud Run overrides PORT (always 8080) and the deploy
# script sets API_UPSTREAM to the api service URL (scripts/deploy_frontend.sh).
ENV PORT=80 \
    API_UPSTREAM=http://api:8000

# The built app: index.html + assets/*.js|css (file names contain a content hash, so browsers can cache them)
COPY --from=build /app/dist /usr/share/nginx/html/

# nginx listens on $PORT inside the container (80 by default). EXPOSE is documentation only; the host port is
# opened by docker-compose.yml (ports: "${FRONTEND_PORT:-8080}:80"), so the app is at http://<host>:8080.
EXPOSE 80
# No CMD needed: the nginx base image already starts nginx in the foreground.
