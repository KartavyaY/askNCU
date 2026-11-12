FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" FEEDBACK_DATA_DIR=/app/data
WORKDIR /app

# Step 1: third-party dependencies only. The workspace root (pyproject.toml + uv.lock)
# lists every member, so each member's pyproject.toml must be present for uv to resolve.
COPY pyproject.toml uv.lock ./
COPY packages/askncu-core/pyproject.toml packages/askncu-core/pyproject.toml
COPY services/feedback/pyproject.toml services/feedback/pyproject.toml
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-workspace --package askncu-feedback-service

# Step 2: our own code. Source edits only rebuild from here.
COPY packages/askncu-core packages/askncu-core
COPY services/feedback services/feedback
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-editable --package askncu-feedback-service

# Runs as uid 10001. A bind-mounted /app/data must be writable by that uid
# (named volumes inherit the ownership set here).
RUN useradd --system --create-home --uid 10001 askncu \
    && mkdir -p /app/data && chown askncu /app/data
USER askncu
VOLUME /app/data
EXPOSE 8005
CMD ["uvicorn", "feedback_service.app:app", "--host", "0.0.0.0", "--port", "8005"]
