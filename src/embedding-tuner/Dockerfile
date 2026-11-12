# ResearchPulse – embedding-tuner container
# Build context is the repo root:  docker build -f src/embedding-tuner/Dockerfile -t researchpulse-embedding_tuner .
# Build one image: docker compose build embedding_tuner   (all images: just build; push to Artifact Registry: just push-images)
# Run it alone:    docker compose run --rm --no-deps embedding_tuner   (shell inside the image: add `bash` at the end)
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
COPY src/embedding-tuner/pyproject.toml src/embedding-tuner/uv.lock /app/src/embedding-tuner/
WORKDIR /app/src/embedding-tuner
# 1) dependencies only (cached layer)  2) project code
# --locked: install exactly what uv.lock pins and fail the build if uv.lock no longer matches pyproject.toml
#   (fix: `just lock`); stricter than --frozen, which would silently use a stale lock.
# --no-dev: no dev-only packages. --no-install-project: third-party packages only, so this slow layer is reused
#   from cache until pyproject.toml or uv.lock (or src/shared) change.
RUN uv sync --locked --no-dev --no-install-project
COPY src/embedding-tuner/embtune ./embtune
# unit tests live with the container and run inside it: just test
# pytest is not installed in the image; `just test` adds it at run time (uv run --no-sync --with pytest),
# so the tests run against exactly the dependencies the stage ships with.
COPY src/embedding-tuner/tests ./tests
# Second sync installs only the stage package itself (dependencies are already there), which also creates the
# console script rp-embtune from [project.scripts].
RUN uv sync --locked --no-dev
# configs/ is baked in after the code so the image also runs standalone (e.g. pulled from Artifact Registry);
# docker-compose.yml mounts ./configs read-only over it, so pipeline.yaml edits apply without a rebuild.
COPY configs /app/configs

# Version metadata recorded in every manifest (rp_common/versioning.py -> code_version.image_version / git_commit).
# Declared last so a different value only rebuilds this tiny layer. docker-compose.yml passes no build args, so the
# image keeps these defaults; the real commit comes from the GIT_COMMIT environment variable that docker-compose.yml
# sets at run time for the pipeline services (exported by the justfile from `git rev-parse --short HEAD`).
ARG IMAGE_VERSION=0.2.0
ARG GIT_COMMIT=unknown
ENV IMAGE_VERSION=$IMAGE_VERSION GIT_COMMIT=$GIT_COMMIT
# One-shot job: fine-tunes the MiniLM retrieval encoder on the rag snapshot's papers (title -> abstract
# pairs), evaluates recall@k before / after, writes models/embedding/<snapshot_id>/ and exits.
# CPU-only torch wheels (see pyproject.toml), so no GPU / CUDA base image is needed; a GPU machine
# on Vertex AI only speeds it up.
# Lecture pattern: one image, two uses. No arguments -> shell (docker run --rm -it <image>);
# arguments -> `uv run python "$@"`, e.g. -m embtune.main --snapshot-id <sid> (docker-compose.yml,
# Vertex AI pipeline). The console script rp-embtune still exists in the venv.
COPY src/embedding-tuner/docker-entrypoint.sh ./docker-entrypoint.sh
ENTRYPOINT ["/bin/bash", "./docker-entrypoint.sh"]
