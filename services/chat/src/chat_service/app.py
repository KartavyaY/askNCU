"""Chat service: question in, server-sent events out.

Run: uv run uvicorn chat_service.app:app --host 127.0.0.1 --port 8001

Stateless: it holds no data. It asks the search service for chunks, applies nothing itself
(search applies the MIN_SCORE gate: no chunks means gated), calls the llm service, validates
the citations and streams `delta` / `done` / `error` events as SSE (`data: {json}\\n\\n`).
The events are exactly what the chat page has always received, plus the additive `provider`
and `llm_called` fields (see answer.py). Internal service, no auth of its own: never publish
its port.

A bad request is a 422 `{"kind": "error", "detail": [...]}` that never echoes the question.
"""

import json
import logging
import time
from collections.abc import AsyncIterator, Callable, Iterator
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from prometheus_client import CollectorRegistry, Histogram
from pydantic import field_validator

from askncu_core.chat import ChatRequest
from askncu_core.clients.llm import TextStream
from askncu_core.http import add_internal_guard
from askncu_core.observability import get_metrics_registry, setup_observability
from askncu_core.schemas import StoredChunk
from askncu_core.streaming import aiter_closing
from chat_service.answer import answer
from chat_service.prompt import Turn
from chat_service.settings import Settings, get_settings

log = logging.getLogger(__name__)


def create_app(
    settings: Settings,
    *,
    retriever: Callable[[str], list[StoredChunk]] | None = None,
    stream_chat: Callable[[list[dict[str, str]]], TextStream] | None = None,
) -> FastAPI:
    """`retriever` and `stream_chat` are injected in tests; by default they come from the
    search and llm clients, built from settings on first use."""

    class Body(ChatRequest):
        @field_validator("question")
        @classmethod
        def check_question(cls, value: str) -> str:
            value = value.strip()
            if not value:
                raise ValueError("question must not be empty")
            if len(value) > settings.max_question_chars:
                raise ValueError(
                    f"question must be at most {settings.max_question_chars} characters"
                )
            return value

    app = FastAPI(title="askNCU chat")
    setup_observability(
        app,
        service_name="chat",
        otlp_endpoint=settings.otel_exporter_otlp_endpoint or None,
        metrics=settings.metrics_enabled,
        json_logs=settings.log_json,
    )
    add_internal_guard(app, settings.allowed_hosts)
    registry = get_metrics_registry(app) or CollectorRegistry()
    latency = Histogram(
        "chat_latency_seconds",
        "Seconds from the start of a chat request to its done or error event",
        buckets=(0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320),
        registry=registry,
    )

    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
        # No "input": it would echo the question text.
        detail = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in exc.errors()]
        return JSONResponse({"kind": "error", "detail": detail}, status_code=422)

    async def sse(events: Iterator[dict[str, Any]], started: float) -> AsyncIterator[str]:
        """Server-sent events from the (blocking) answer generator. If the client goes away,
        `events` is closed at once, which in turn closes the llm stream."""
        timed = False
        async for event in aiter_closing(events):
            if not timed and event["type"] in ("done", "error"):
                timed = True
                latency.observe(time.perf_counter() - started)
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"

    @app.post("/chat")
    def chat(req: Body) -> StreamingResponse:
        started = time.perf_counter()
        history = [Turn(role=t.role, content=t.content) for t in req.history]
        events = answer(
            req.question, history, retriever=retriever, stream_chat=stream_chat, settings=settings
        )
        return StreamingResponse(
            sse(events, started),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app(get_settings())
