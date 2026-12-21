# syntax=docker/dockerfile:1

# The builder installs the locked Python environment and project separately so
# dependency layers stay cached when only application source files change.
FROM python:3.12-slim-trixie AS builder
COPY --from=ghcr.io/astral-sh/uv:0.12.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --no-install-project

COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable

# The runtime stage contains only Python, the installed environment, and the
# trained model. Build tools, uv, tests, notebooks, and dataset files stay out.
FROM python:3.12-slim-trixie AS runtime

ENV HOST=0.0.0.0 \
    NUMBA_CACHE_DIR=/tmp/numba \
    PORT=8000 \
    PYTHONUNBUFFERED=1 \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app

# A dedicated unprivileged account limits the impact of a compromised request.
RUN groupadd --gid 10001 app \
    && useradd --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

COPY --from=builder --chown=app:app /app/.venv /app/.venv
COPY --chown=app:app artifacts/model ./artifacts/model

USER app

EXPOSE 8000

# The probe uses Python's standard library, avoiding an extra curl package in
# the final image. PORT also works when a hosting platform overrides its value.
# Numba writes its compiled function cache below /tmp, which remains the only
# writable location when Compose starts the container with a read-only root.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen(f\"http://127.0.0.1:{os.environ['PORT']}/health\", timeout=3).read()"]

CMD ["serve-api"]
