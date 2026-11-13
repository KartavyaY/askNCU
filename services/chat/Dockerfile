FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

# Stateless: no volumes. No torch and no provider SDKs here: search embeds, llm talks to
# Gemini/Groq, and chat only calls them over HTTP.
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH"
WORKDIR /app

# Step 1: third-party dependencies only.
COPY pyproject.toml uv.lock ./
COPY packages/askncu-core/pyproject.toml packages/askncu-core/pyproject.toml
COPY services/chat/pyproject.toml services/chat/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package askncu-chat-service

# Step 2: our own code.
COPY packages/askncu-core packages/askncu-core
COPY services/chat services/chat
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package askncu-chat-service

# Runs as uid 10001. Internal service: never publish its port to the network (the gateway
# is the only way in).
RUN useradd --system --create-home --uid 10001 askncu
USER askncu
EXPOSE 8001
CMD ["uvicorn", "chat_service.app:app", "--host", "0.0.0.0", "--port", "8001"]
