"""LLM service: chat streaming, image transcription and provider info.

Run: uv run uvicorn llm_service.app:app --host 127.0.0.1 --port 8002
The only process that holds API keys. Message and prompt text is never logged or
used as a metric label.
"""

import base64
import binascii
import json
import logging
import time
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Histogram
from pydantic import BaseModel, Field

from askncu_core.errors import LLMBlockedError, LLMBusyError, LLMConfigError, LLMError
from askncu_core.http import add_internal_guard
from askncu_core.observability import get_metrics_registry, setup_observability
from askncu_core.streaming import aiter_closing
from llm_service import llm
from llm_service.settings import Settings, get_settings

log = logging.getLogger(__name__)

MAX_IMAGE_BYTES = 20 * 1024 * 1024
_TTFT_BUCKETS = (0.25, 0.5, 1, 2, 4, 8, 15, 30, 60, 120)


# Size caps on chat input: the monolith's prompt (TOP_K chunks of CHUNK_CHARS, plus
# history) must stay well under 100k characters per message and 60 messages, or its
# requests would be rejected here.
class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(max_length=100_000)


class ChatStreamIn(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=60)


class TranscribeIn(BaseModel):
    # Oversize is rejected by validation before any decoding (see the 413 handler).
    png_b64: str = Field(max_length=MAX_IMAGE_BYTES * 4 // 3 + 4)
    prompt: str = Field(max_length=20_000)


def _kind(status: int, kind: str, **extra: str) -> JSONResponse:
    return JSONResponse({"kind": kind, **extra}, status_code=status)


def _line(obj: dict) -> bytes:
    return (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")


def create_app(settings: Settings) -> FastAPI:
    app = FastAPI(title="askNCU llm")
    setup_observability(
        app,
        service_name="llm",
        otlp_endpoint=settings.otel_exporter_otlp_endpoint or None,
        metrics=settings.metrics_enabled,
        json_logs=settings.log_json,
    )
    add_internal_guard(app, settings.allowed_hosts)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = exc.errors()
        if any(
            e.get("loc", [])[-1:] == ("png_b64",) and e["type"] == "string_too_long" for e in errors
        ):
            return JSONResponse(
                {"kind": "unreadable", "detail": "image too large"}, status_code=413
            )
        # No "input": it would echo prompt text. kind "error" so callers show the
        # generic error, not "busy".
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in errors]
        return JSONResponse({"kind": "error", "detail": detail}, status_code=422)

    registry = get_metrics_registry(app) or CollectorRegistry()
    requests_total = Counter(
        "llm_requests",
        "Provider attempts by outcome (ok, fallback, busy, error, blocked)",
        ["provider", "outcome"],
        registry=registry,
    )
    ttft = Histogram(
        "llm_time_to_first_token_seconds",
        "Seconds from request to the first text from a provider",
        buckets=_TTFT_BUCKETS,
        registry=registry,
    )

    def models() -> dict[str, str | None]:
        return {
            "gemini": settings.gemini_model or None,
            "groq": settings.groq_model or None,
        }

    @app.post("/v1/chat/stream")
    def chat_stream(req: ChatStreamIn):
        if not llm.provider_order(settings):
            return _kind(503, "unavailable")
        started = time.perf_counter()
        stream = llm.stream_chat(
            [m.model_dump() for m in req.messages],
            settings,
            on_attempt=lambda provider, outcome: requests_total.labels(provider, outcome).inc(),
        )
        deltas = iter(stream)
        # Headers go out only once a provider has produced text, so provider
        # fallback stays inside this service and callers see a clean 503 if all are busy.
        try:
            first = next(deltas, None)
        except LLMBusyError as exc:
            log.warning("All LLM providers busy: %s", exc)
            return _kind(503, "busy")
        except LLMConfigError as exc:
            log.warning("LLM provider misconfigured: %s (check GEMINI_API_KEY / model)", exc)
            return _kind(502, "error")
        except LLMError as exc:
            log.warning("LLM call failed before any text: %s", exc)
            return _kind(502, "error")
        except Exception:
            log.exception("Unexpected LLM failure before any text")
            return _kind(502, "error")
        if first is not None:
            ttft.observe(time.perf_counter() - started)

        async def body() -> AsyncIterator[bytes]:
            try:
                if first is not None:
                    yield _line({"type": "delta", "text": first})
                # aiter_closing closes the provider stream if the client goes away.
                async for text in aiter_closing(deltas):
                    yield _line({"type": "delta", "text": text})
            except LLMBusyError as exc:
                log.warning("LLM busy mid-stream: %s", exc)
                yield _line({"type": "error", "kind": "busy"})
                return
            except Exception:
                log.exception("LLM failed mid-stream")
                yield _line({"type": "error", "kind": "error"})
                return
            provider = stream.provider
            yield _line(
                {
                    "type": "done",
                    "finish_reason": stream.finish_reason,
                    "provider": provider,
                    "model": models().get(provider) if provider else None,
                }
            )

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        if stream.provider:  # known once the first text (or the end) has been seen
            headers["X-LLM-Provider"] = stream.provider
        return StreamingResponse(body(), media_type="application/x-ndjson", headers=headers)

    @app.post("/v1/transcribe")
    def transcribe(req: TranscribeIn):
        if "gemini" not in llm.provider_order(settings):
            return _kind(503, "unavailable")
        try:
            png = base64.b64decode(req.png_b64, validate=True)
        except (binascii.Error, ValueError):
            return JSONResponse({"detail": "png_b64 is not valid base64"}, status_code=422)
        if len(png) > MAX_IMAGE_BYTES:
            return JSONResponse(
                {"kind": "unreadable", "detail": "image too large"}, status_code=413
            )
        try:
            text = llm.transcribe_image(png, req.prompt, settings)
        except LLMBusyError as exc:
            requests_total.labels("gemini", "busy").inc()
            log.warning("Transcribe: gemini busy: %s", exc)
            return _kind(503, "busy")
        except LLMBlockedError as exc:
            requests_total.labels("gemini", "blocked").inc()
            return _kind(422, "blocked", reason=exc.reason)
        except LLMConfigError as exc:
            requests_total.labels("gemini", "error").inc()
            log.warning("Transcribe: gemini misconfigured: %s (check GEMINI_API_KEY / model)", exc)
            return _kind(503, "unavailable")  # setup problem: never cached as unreadable
        except LLMError as exc:
            requests_total.labels("gemini", "error").inc()
            log.warning("Transcribe failed: %s", exc)
            return _kind(502, "unreadable")
        requests_total.labels("gemini", "ok").inc()
        return {"text": text, "model": settings.gemini_model}

    @app.get("/v1/info")
    async def info() -> dict:
        """Which providers are set up. Never includes a key."""
        order = llm.provider_order(settings)
        return {
            "providers": order,
            "primary": settings.provider,
            "models": models(),
            "ocr_model": settings.gemini_model if "gemini" in order else None,
        }

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app(get_settings())
