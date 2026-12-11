# ResearchPulse – api container
# Build context is the repo root:  docker build -f src/api-service/Dockerfile -t researchpulse-api .
# Build one image: docker compose build api   (all images: just build; push to Artifact Registry: just push-images)
# Run it alone:    docker compose run --rm --no-deps api   (shell inside the image: add `bash` at the end)
#                  `run` does not publish ports; to serve on :8000 use docker compose up -d --no-deps api (or just app)
#
# Base image: official python:3.12-slim (Debian, no compilers or docs), much smaller than python:3.12; the
# pyproject.toml allows >=3.10, the image pins 3.12. There is no USER line, so the process runs as root and files
# it writes into the ./data bind mount are root-owned on the host (that is why `just reset-data` deletes from a container).
# No secrets are baked in: API keys and the GCP service-account key arrive only at run time through
# env_file .env and the read-only ./secrets mount defined in docker-compose.yml.
FROM python:3.12-slim

# uv comes as a static binary copied from the official uv image, pinned to one version (reproducible builds,
# no pip install step, nothing else from that image ends up in ours).
COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /uvx /bin/

# UV_COMPILE_BYTECODE: compile .pyc during the build, so the container starts faster.
# UV_LINK_MODE=copy: copy packages from uv's cache into the venv instead of hard-linking (cache and venv may be
#   on different filesystems/layers; avoids uv's link-failure warning).
# UV_PROJECT_ENVIRONMENT=/opt/venv + PATH: the venv lives outside the source tree and its bin/ comes first on
#   PATH, so CMD, `python` and `docker compose run ... python -m ...` use it without `uv run`.
# PYTHONUNBUFFERED: log lines reach `docker compose logs` immediately.
# DATA_ROOT / REPO_ROOT / PIPELINE_CONFIG: defaults read by rp_common; docker-compose.yml mounts ./data and
#   ./configs at exactly these paths.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    DATA_ROOT=/app/data \
    REPO_ROOT=/app \
    PIPELINE_CONFIG=/app/configs/pipeline.yaml

WORKDIR /app
# rp-common (src/shared) is a local path dependency ([tool.uv.sources] in pyproject.toml: ../shared), so it is
# copied to the matching path before the first `uv sync`. Side effect: editing src/shared invalidates the
# dependency layer below. Only pyproject.toml + uv.lock are copied next, so code edits do not invalidate it either.
COPY src/shared /app/src/shared
COPY src/api-service/pyproject.toml src/api-service/uv.lock /app/src/api-service/
WORKDIR /app/src/api-service
# 1) dependencies only (cached layer)  2) project code
# --locked: install exactly what uv.lock pins and fail the build if uv.lock no longer matches pyproject.toml
#   (fix: `just lock`); stricter than --frozen, which would silently use a stale lock.
# --no-dev: no dev-only packages. --no-install-project: third-party packages only, so this slow layer is reused
#   from cache until pyproject.toml or uv.lock (or src/shared) change.
RUN uv sync --locked --no-dev --no-install-project
COPY src/api-service/api ./api
# unit / smoke / system tests live with the container and run inside it: just test
COPY src/api-service/tests ./tests
# Second sync installs only the stage package itself (dependencies are already there), which also creates the
# console script rp-api from [project.scripts].
RUN uv sync --locked --no-dev
# Bake the query-embedding model (MiniLM via fastembed, ~90 MB of ONNX files) into the image, so the first
# /api/search or /explain of a fresh container does not download it. On Cloud Run every cold start is a fresh
# container with no ./data mount, so without this the first request would wait on the download every time.
# docker-compose.yml still sets FASTEMBED_CACHE_PATH=/app/data/.model_cache for the pipeline services (shared cache
# on the VM); the api honours the same variable, and this ENV only applies when compose does not override it.
ENV FASTEMBED_CACHE_PATH=/opt/models
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('sentence-transformers/all-MiniLM-L6-v2', cache_dir='/opt/models')"
# MS5: the fine-tuned retrieval encoder too (rag.embedding_model = models/embedding/<sid>/onnx, ~90 MB). The api
# embeds /explain and /api/search queries with the model the rag manifest names (api.main.query_encoder), and
# rp_common.embeddings looks for it at $FASTEMBED_CACHE_PATH/<model path> = /opt/models/models/embedding/<sid>/onnx
# before pulling it from the bucket. The base MiniLM above stays: post search embeds with the topic model's
# (base) encoder, and a rag snapshot built before MS5 names the base model. The build context gets the folder from
# scripts/stage_models.py (push_images.sh runs it and checks the result); without it (CI, a plain `docker compose
# build`) only the README is copied and the api pulls the model from the bucket on first use.
COPY src/api-service/models /opt/models/models
# configs/ is baked in after the code so the image also runs standalone (e.g. pulled from Artifact Registry);
# docker-compose.yml mounts ./configs read-only over it, so pipeline.yaml edits apply without a rebuild.
COPY configs /app/configs

# Version metadata (same block as the pipeline images, where it is written into each manifest). Declared last so a
# different value only rebuilds this tiny layer. docker-compose.yml passes no build args and, unlike the pipeline
# services, sets no GIT_COMMIT for api, so this container keeps the defaults below.
ARG IMAGE_VERSION=0.2.0
ARG GIT_COMMIT=unknown
ENV IMAGE_VERSION=$IMAGE_VERSION GIT_COMMIT=$GIT_COMMIT
# Long-running server (restart: unless-stopped in docker-compose.yml): api.main:main starts uvicorn on
# 0.0.0.0:${PORT:-8000}. There is no EXPOSE line; docker-compose.yml publishes it as host 8000 -> container 8000,
# and the frontend's nginx reaches it as api:8000 on the compose network.
CMD ["rp-api"]
