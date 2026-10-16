# ResearchPulse – api container
# Build context is the repo root:  docker build -f src/api-service/Dockerfile -t researchpulse-api .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    DATA_ROOT=/app/data \
    REPO_ROOT=/app \
    PIPELINE_CONFIG=/app/configs/pipeline.yaml

WORKDIR /app
COPY src/shared/rp_common /app/src/shared/rp_common
COPY src/api-service/pyproject.toml src/api-service/uv.lock /app/src/api-service/
WORKDIR /app/src/api-service
# 1) dependencies only (cached layer)  2) project code
RUN uv sync --locked --no-dev --no-install-project
COPY src/api-service/src ./src
RUN uv sync --locked --no-dev
COPY configs /app/configs

ARG IMAGE_VERSION=0.2.0
ARG GIT_COMMIT=unknown
ENV IMAGE_VERSION=$IMAGE_VERSION GIT_COMMIT=$GIT_COMMIT
CMD ["rp-api"]
