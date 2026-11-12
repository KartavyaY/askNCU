FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# Step 1: third-party dependencies only (cached until pyproject/uv.lock change).
COPY pyproject.toml uv.lock ./
COPY packages/askncu-core/pyproject.toml packages/askncu-core/pyproject.toml
COPY services/llm/pyproject.toml services/llm/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package askncu-llm-service

# Step 2: our own code.
COPY packages/askncu-core packages/askncu-core
COPY services/llm services/llm
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package askncu-llm-service

# No data volume and no .env baked in: pass GEMINI_API_KEY, GEMINI_MODEL, GROQ_API_KEY,
# GROQ_MODEL, LLM_PROVIDER ... at run time (env vars or --env-file), never in the image.
RUN useradd --system --create-home --uid 10001 askncu
USER askncu
EXPOSE 8002
CMD ["uvicorn", "llm_service.app:app", "--host", "0.0.0.0", "--port", "8002"]
