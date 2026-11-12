"""Tracing, metrics and JSON logs for a FastAPI service. Everything is off by default.

Nothing here reads the environment: the caller passes the settings in.
"""

import json
import logging
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram
from prometheus_client import generate_latest as _generate_latest
from starlette.types import ASGIApp, Message, Receive, Scope, Send

_lock = threading.Lock()
_provider: Any = None  # our own TracerProvider, deliberately not set as the OTel global
_json_logging_set = False

_LATENCY_BUCKETS = (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)
_METHODS = {"GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"}


def _make_span_exporter(endpoint: str) -> Any:
    """The OTLP HTTP exporter. Imported lazily; tests replace this to avoid the network."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

    return OTLPSpanExporter(endpoint=_traces_url(endpoint))


def _traces_url(endpoint: str) -> str:
    base = endpoint.rstrip("/")
    return base if base.endswith("/v1/traces") else f"{base}/v1/traces"


def _setup_tracing(
    app: FastAPI, service_name: str, otlp_endpoint: str, tracer_provider: Any = None
) -> None:
    """Spans go to `tracer_provider` if given, else to one provider created on first use.

    The provider is passed to the instrumentors rather than set as the OTel global
    (which can only be set once per process), so apps and tests never fight over it."""
    global _provider
    from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    with _lock:
        provider = tracer_provider
        if provider is None:
            if _provider is None:
                _provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
                _provider.add_span_processor(BatchSpanProcessor(_make_span_exporter(otlp_endpoint)))
            provider = _provider
        httpx_instrumentor = HTTPXClientInstrumentor()
        if not httpx_instrumentor.is_instrumented_by_opentelemetry:
            httpx_instrumentor.instrument(tracer_provider=provider)
    # Per-chunk "send"/"receive" spans would turn every SSE chunk into a span.
    FastAPIInstrumentor.instrument_app(
        app, tracer_provider=provider, exclude_spans=["send", "receive"]
    )


def reset_tracing() -> None:
    """Forget the shared provider and remove httpx instrumentation (for tests)."""
    global _provider
    with _lock:
        provider, _provider = _provider, None
    if provider is not None:
        provider.shutdown()
    if "opentelemetry.instrumentation.httpx" in sys.modules:
        from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

        instrumentor = HTTPXClientInstrumentor()
        if instrumentor.is_instrumented_by_opentelemetry:
            instrumentor.uninstrument()


class MetricsMiddleware:
    """Counts requests and times them by method, route template and status.

    Plain ASGI (not BaseHTTPMiddleware) so streamed responses pass straight through."""

    def __init__(self, app: ASGIApp, *, requests: Counter, latency: Histogram):
        self.app = app
        self.requests = requests
        self.latency = latency

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        status = {"code": 500}
        start = time.perf_counter()

        async def send_wrapper(message: Message) -> None:
            if message["type"] == "http.response.start":
                status["code"] = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        finally:
            route = scope.get("route")
            # Unmatched paths (static files, 404s) share one label: no unbounded cardinality.
            template = getattr(route, "path", None) or "unmatched"
            method = scope.get("method", "")
            if method not in _METHODS:
                method = "OTHER"
            self.requests.labels(method, template, str(status["code"])).inc()
            self.latency.labels(method, template).observe(time.perf_counter() - start)


def _setup_metrics(app: FastAPI) -> None:
    registry = CollectorRegistry()
    requests = Counter(
        "http_requests_total",
        "HTTP requests",
        ["method", "route", "status"],
        registry=registry,
    )
    latency = Histogram(
        "http_request_duration_seconds",
        "HTTP request latency",
        ["method", "route"],
        buckets=_LATENCY_BUCKETS,
        registry=registry,
    )
    app.state.metrics_registry = registry
    app.add_middleware(MetricsMiddleware, requests=requests, latency=latency)

    def metrics() -> Response:
        return Response(_generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    app.add_api_route("/metrics", metrics, methods=["GET"], include_in_schema=False)


def get_metrics_registry(app: FastAPI) -> CollectorRegistry | None:
    """The app's metrics registry, for registering app metrics; None when metrics are off."""
    return getattr(app.state, "metrics_registry", None)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "time": self.formatTime(record),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": _current_trace_id(),
        }
        if record.exc_info:
            data["exception"] = self.formatException(record.exc_info)
        return json.dumps(data, ensure_ascii=False)


def _current_trace_id() -> str:
    trace = sys.modules.get("opentelemetry.trace")
    if trace is None:  # tracing never set up: don't import it just for log lines
        return ""
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else ""


def _setup_json_logs() -> None:
    global _json_logging_set
    with _lock:
        if _json_logging_set:
            return
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root = logging.getLogger()
        root.handlers[:] = [handler]
        # uvicorn's loggers have their own handlers and don't propagate to the root.
        for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
            for h in logging.getLogger(name).handlers:
                h.setFormatter(JsonFormatter())
        logging.getLogger("httpx").setLevel(logging.WARNING)  # one INFO line per request
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
        _json_logging_set = True


def setup_observability(
    app: FastAPI,
    *,
    service_name: str,
    otlp_endpoint: str | None,
    metrics: bool,
    json_logs: bool,
    tracer_provider: Any = None,
) -> None:
    """Idempotent per app. Call before adding static mounts, so `/metrics` wins.

    A second call on the same app is a no-op, unless it names a different service."""
    done = getattr(app.state, "observability_service", None)
    if done is not None:
        if done != service_name:
            raise ValueError(f"observability already set up for {done!r}, not {service_name!r}")
        return
    if json_logs:
        _setup_json_logs()
    if otlp_endpoint or tracer_provider is not None:
        _setup_tracing(app, service_name, otlp_endpoint or "", tracer_provider)
    if metrics:
        _setup_metrics(app)
    app.state.observability_service = service_name
