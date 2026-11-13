FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

# The sources folder (uploads) and data (OCR cache) are volumes: documents are uploaded
# through the admin panel and must survive restarts. No torch here: embedding is the
# search service's job.
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" DOCUMENTS_DATA_DIR=/app/data DOCUMENTS_SOURCES_DIR=/app/sources
WORKDIR /app

# Step 1: third-party dependencies only.
COPY pyproject.toml uv.lock ./
COPY packages/askncu-core/pyproject.toml packages/askncu-core/pyproject.toml
COPY services/documents/pyproject.toml services/documents/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package askncu-documents-service

# Step 2: our own code.
COPY packages/askncu-core packages/askncu-core
COPY services/documents services/documents
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package askncu-documents-service

# Runs as uid 10001. Bind-mounted /app/data and /app/sources must be writable by that uid
# (named volumes inherit the ownership set here). ONE worker only: the indexer lock and
# thread live in this process. Internal service: never publish its port to the network.
RUN useradd --system --create-home --uid 10001 askncu \
    && mkdir -p /app/data /app/sources && chown askncu /app/data /app/sources
USER askncu
VOLUME ["/app/data", "/app/sources"]
EXPOSE 8004
CMD ["uvicorn", "documents_service.app:app", "--host", "0.0.0.0", "--port", "8004"]
