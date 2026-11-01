#!/bin/bash
# Container entrypoint (lecture pattern: one image, two uses). Dockerfile: ENTRYPOINT ["/bin/bash", "./docker-entrypoint.sh"]
#   no arguments  -> development: an interactive shell in the image's environment
#                    docker run --rm -it <image>
#   arguments     -> production: run python with them, e.g. the pipeline step
#                    docker run --rm <image> -m preprocessing.main --snapshot-id 20261023T064636Z-158194
# docker-compose.yml and the Vertex AI pipeline always pass arguments (-m <package>.main ...).
# set -euo pipefail: stop at the first error instead of carrying on half-broken.
# exec: python replaces this shell as PID 1, so it receives stop signals and its exit code is the container's.
# --no-sync: the image's venv (/opt/venv) is already installed from uv.lock at build time; never re-resolve at run time.
set -euo pipefail
if [[ $# -eq 0 ]]; then
    exec uv run --no-sync bash
else
    exec uv run --no-sync python "$@"
fi
