FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

# Stateless: no volumes, no torch, no provider SDKs. The static pages (web/) are copied in.
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" GATEWAY_WEB_DIR=/app/web
WORKDIR /app

# Step 1: third-party dependencies only.
COPY pyproject.toml uv.lock ./
COPY packages/askncu-core/pyproject.toml packages/askncu-core/pyproject.toml
COPY services/gateway/pyproject.toml services/gateway/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package askncu-gateway-service

# Step 2: our own code and the static pages.
COPY packages/askncu-core packages/askncu-core
COPY services/gateway services/gateway
COPY web web
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package askncu-gateway-service

# Runs as uid 10001. THE ONLY IMAGE WHOSE PORT MAY BE PUBLISHED to the campus network: every
# other service has unauthenticated routes and stays on the internal network.
RUN useradd --system --create-home --uid 10001 askncu
USER askncu
EXPOSE 8000
CMD ["uvicorn", "gateway_service.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-proxy-headers"]
