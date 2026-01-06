# syntax=docker/dockerfile:1.7

# --- builder ---
FROM python:3.13-slim-bookworm AS builder

# pull a pinned uv binary; bumping uv = bumping this digest.
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /usr/local/bin/uv

WORKDIR /app

# deps first for layer caching
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

RUN uv sync --frozen --no-dev


# --- runtime ---
FROM python:3.13-slim-bookworm AS runtime

RUN groupadd --system relay && useradd --system --gid relay --no-create-home relay

WORKDIR /app
COPY --from=builder --chown=relay:relay /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

USER relay
EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=5s --retries=3 \
  CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8080/healthz', timeout=2).read()" || exit 1

CMD ["uvicorn", "relay_gateway.main:app", "--host", "0.0.0.0", "--port", "8080"]
