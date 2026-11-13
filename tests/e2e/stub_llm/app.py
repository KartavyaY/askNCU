"""Stub llm service for the Compose end-to-end test. It never talks to a provider.

Same contract as services/llm: /health, GET /v1/info,
POST /v1/chat/stream (NDJSON) and POST /v1/transcribe. The answer is fixed text citing [1],
so a real chat service can verify the citation against the real retrieved chunk. Imports
only askncu_core and FastAPI (no groq, no google.genai).
Run: uvicorn stub_llm.app:app --host 0.0.0.0 --port 8002
"""

import json
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from askncu_core.http import add_internal_guard
from askncu_core.observability import setup_observability

ANSWER_PARTS = ["According to the NCU ", "documents, here is the answer [1]."]


class Settings(BaseSettings):
    """Same LLM_ names as the real llm service, so compose.e2e.yaml's env works for both."""

    model_config = SettingsConfigDict(env_prefix="LLM_", extra="ignore")
    otel_exporter_otlp_endpoint: str | None = None


@lru_cache
def get_settings() -> Settings:
    return Settings()


class _Message(BaseModel):
    """Same limits as llm_service.app.Message / ChatStreamIn (the stub must not accept what
    the real service would refuse)."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=100_000)


class _Body(BaseModel):
    messages: list[_Message] = Field(min_length=1, max_length=60)


def _line(obj: dict) -> bytes:
    return (json.dumps(obj) + "\n").encode()


def create_app(
    *, otlp_endpoint: str | None = None, allowed_hosts: list[str] | None = None
) -> FastAPI:
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI(title="askNCU llm stub")
    setup_observability(
        app, service_name="llm", otlp_endpoint=otlp_endpoint, metrics=True, json_logs=False
    )
    add_internal_guard(app, allowed_hosts or ["127.0.0.1", "localhost", "llm"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Same body as the real service: kind "error", and no "input" (it would echo prompts).
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"kind": "error", "detail": detail}, status_code=422)

    @app.post("/v1/chat/stream")
    def chat_stream(body: _Body):
        def lines():
            for part in ANSWER_PARTS:
                yield _line({"type": "delta", "text": part})
            yield _line(
                {"type": "done", "finish_reason": "stop", "provider": "stub", "model": "stub"}
            )

        return StreamingResponse(
            lines(),
            media_type="application/x-ndjson",
            headers={"X-LLM-Provider": "stub"},
        )

    @app.post("/v1/transcribe")
    def transcribe():
        return JSONResponse({"kind": "unavailable"}, status_code=503)

    @app.get("/v1/info")
    def info() -> dict:
        return {
            "providers": ["stub"],
            "primary": "stub",
            "models": {"stub": "stub"},
            "ocr_model": None,
        }

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app(otlp_endpoint=get_settings().otel_exporter_otlp_endpoint or None)
