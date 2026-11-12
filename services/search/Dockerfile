FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

# HF_HOME is a volume so the embedding model (downloaded on first start, ~2 GB for
# bge-m3) survives restarts. The model is NOT downloaded at build time.
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" SEARCH_DATA_DIR=/app/data HF_HOME=/app/hf-cache
WORKDIR /app

# Step 1: third-party dependencies only. On Linux torch comes from the PyTorch CPU index
# (see [tool.uv] in pyproject.toml): the default wheels bundle CUDA and are several GB.
COPY pyproject.toml uv.lock ./
COPY packages/askncu-core/pyproject.toml packages/askncu-core/pyproject.toml
COPY services/search/pyproject.toml services/search/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package askncu-search-service

# Step 2: our own code.
COPY packages/askncu-core packages/askncu-core
COPY services/search services/search
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package askncu-search-service

# Runs as uid 10001. Bind-mounted /app/data and /app/hf-cache must be writable by that uid
# (named volumes inherit the ownership set here). ONE worker only: it owns Chroma.
RUN useradd --system --create-home --uid 10001 askncu \
    && mkdir -p /app/data /app/hf-cache && chown askncu /app/data /app/hf-cache
USER askncu
VOLUME ["/app/data", "/app/hf-cache"]
EXPOSE 8003
CMD ["uvicorn", "search_service.app:app", "--host", "0.0.0.0", "--port", "8003"]
