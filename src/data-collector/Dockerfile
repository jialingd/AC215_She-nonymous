# ResearchPulse – ingestion container
# Build context is the repo root:  docker build -f src/data-collector/Dockerfile -t researchpulse-ingestion .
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
COPY src/data-collector/pyproject.toml src/data-collector/uv.lock /app/src/data-collector/
WORKDIR /app/src/data-collector
# 1) dependencies only (cached layer)  2) project code
RUN uv sync --locked --no-dev --no-install-project
COPY src/data-collector/src ./src
# unit tests live with the container and run inside it: just test
COPY src/data-collector/tests ./tests
RUN uv sync --locked --no-dev
COPY configs /app/configs

ARG IMAGE_VERSION=0.2.0
ARG GIT_COMMIT=unknown
ENV IMAGE_VERSION=$IMAGE_VERSION GIT_COMMIT=$GIT_COMMIT
CMD ["rp-ingestion"]
