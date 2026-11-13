# Stub llm for the e2e stack only (compose.e2e.yaml). Built from the repo root, like every
# service image. It reuses the chat service's dependency set (FastAPI, askncu-core, OpenTelemetry):
# no groq, no google-genai, no keys.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" PYTHONPATH=/app
WORKDIR /app

COPY pyproject.toml uv.lock ./
COPY packages/askncu-core/pyproject.toml packages/askncu-core/pyproject.toml
COPY services/chat/pyproject.toml services/chat/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package askncu-chat-service

COPY packages/askncu-core packages/askncu-core
COPY services/chat services/chat
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package askncu-chat-service

COPY tests/e2e/stub_llm /app/stub_llm

RUN useradd --system --create-home --uid 10001 askncu
USER askncu
EXPOSE 8002
CMD ["uvicorn", "stub_llm.app:app", "--host", "0.0.0.0", "--port", "8002"]
