# ResearchPulse – topic_model container
# Build context is the repo root:  docker build -f src/model-training/Dockerfile -t researchpulse-topic_model .
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.8.15 /uv /uvx /bin/

# hdbscan (used by BERTopic) has no prebuilt wheel for ARM64 / Apple Silicon,
# so uv must compile it from source -> needs a C compiler (slim image has none).
RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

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
COPY src/model-training/pyproject.toml src/model-training/uv.lock /app/src/model-training/
WORKDIR /app/src/model-training
# 1) dependencies only (cached layer)  2) project code
RUN uv sync --locked --no-dev --no-install-project
COPY src/model-training/src ./src
RUN uv sync --locked --no-dev
COPY configs /app/configs

ARG IMAGE_VERSION=0.2.0
ARG GIT_COMMIT=unknown
ENV IMAGE_VERSION=$IMAGE_VERSION GIT_COMMIT=$GIT_COMMIT
CMD ["rp-topic_model"]
