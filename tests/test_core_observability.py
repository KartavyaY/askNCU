import asyncio

import pytest
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from fastapi.testclient import TestClient
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import askncu_core.observability as obs
from askncu_core.observability import get_metrics_registry, setup_observability


def _app(**kw) -> FastAPI:
    app = FastAPI()

    @app.get("/items/{item_id}")
    def item(item_id: int):
        return {"id": item_id}

    @app.get("/stream")
    def stream():
        async def gen():
            for i in range(3):
                yield f"data: {i}\n\n"
                await asyncio.sleep(0)

        return StreamingResponse(gen(), media_type="text/event-stream")

    opts = {"service_name": "t", "otlp_endpoint": None, "metrics": False, "json_logs": False}
    setup_observability(app, **{**opts, **kw})
    return app


def test_defaults_add_nothing(monkeypatch):
    called = []
    monkeypatch.setattr(obs, "_setup_tracing", lambda *a: called.append(a))
    app = _app()
    assert get_metrics_registry(app) is None
    assert TestClient(app).get("/metrics").status_code == 404
    assert not called


def test_metrics_endpoint_counts_requests_by_route_template():
    app = _app(metrics=True)
    client = TestClient(app)
    assert client.get("/items/7").status_code == 200
    assert client.get("/nope").status_code == 404
    text = client.get("/metrics").text
    assert 'http_requests_total{method="GET",route="/items/{item_id}",status="200"} 1.0' in text
    assert 'route="unmatched",status="404"' in text
    assert "http_request_duration_seconds_bucket" in text


def test_streaming_passes_through_with_metrics():
    client = TestClient(_app(metrics=True))
    with client.stream("GET", "/stream") as r:
        chunks = list(r.iter_text())
    assert "".join(chunks) == "data: 0\n\ndata: 1\n\ndata: 2\n\n"
    assert 'route="/stream",status="200"' in client.get("/metrics").text


def test_setup_twice_and_two_apps_do_not_raise():
    app = _app(metrics=True)
    setup_observability(app, service_name="t", otlp_endpoint=None, metrics=True, json_logs=False)
    assert TestClient(app).get("/metrics").status_code == 200
    a, b = _app(metrics=True), _app(metrics=True)
    assert get_metrics_registry(a) is not get_metrics_registry(b)


def test_json_logs(monkeypatch, capsys):
    import logging

    root = logging.getLogger()
    saved, level = root.handlers[:], root.level
    monkeypatch.setattr(obs, "_json_logging_set", False)
    try:
        _app(json_logs=True)
        logging.getLogger("x").info("hello %s", "there")
        err = capsys.readouterr().err.strip().splitlines()[-1]
    finally:
        root.handlers[:] = saved
        root.setLevel(level)
    import json

    data = json.loads(err)
    assert data["message"] == "hello there"
    assert data["trace_id"] == ""
    assert data["level"] == "INFO"


def _traced_app(exporter, **kw):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return _app(tracer_provider=provider, **kw), provider


def test_tracing_with_explicit_provider_records_spans():
    exporter = InMemorySpanExporter()
    app, _ = _traced_app(exporter)
    TestClient(app).get("/items/1")
    names = [s.name for s in exporter.get_finished_spans()]
    assert any("/items/{item_id}" in n for n in names)


def test_streamed_response_has_bounded_span_count():
    exporter = InMemorySpanExporter()
    app, _ = _traced_app(exporter)
    with TestClient(app).stream("GET", "/stream") as r:
        assert "".join(r.iter_text()) == "data: 0\n\ndata: 1\n\ndata: 2\n\n"
    # Only the request span: no span per SSE chunk ("send"/"receive").
    assert len(exporter.get_finished_spans()) == 1


def test_endpoint_builds_exporter_without_network(monkeypatch):
    exporter = InMemorySpanExporter()
    seen = []
    monkeypatch.setattr(
        obs, "_make_span_exporter", lambda endpoint: seen.append(endpoint) or exporter
    )
    import opentelemetry.sdk.trace.export as export

    monkeypatch.setattr(export, "BatchSpanProcessor", SimpleSpanProcessor)
    obs.reset_tracing()
    try:
        app = _app(otlp_endpoint="http://collector:4318")
        _app(otlp_endpoint="http://collector:4318")  # second app reuses the provider
        assert seen == ["http://collector:4318"]
        TestClient(app).get("/items/1")
        assert exporter.get_finished_spans()
        # Not installed as the OTel global.
        assert not isinstance(trace.get_tracer_provider(), TracerProvider)
    finally:
        obs.reset_tracing()


def test_different_service_name_on_same_app_raises():
    app = _app(metrics=True)
    with pytest.raises(ValueError):
        setup_observability(
            app, service_name="other", otlp_endpoint=None, metrics=True, json_logs=False
        )


def test_unknown_http_method_is_labelled_other():
    client = TestClient(_app(metrics=True))
    client.request("BREW", "/items/1")
    assert 'method="OTHER"' in client.get("/metrics").text


def test_exception_in_route_is_reraised_and_counted_as_500():
    app = FastAPI()

    @app.get("/boom")
    def boom():
        raise RuntimeError("boom")

    setup_observability(app, service_name="t", otlp_endpoint=None, metrics=True, json_logs=False)
    client = TestClient(app)
    with pytest.raises(RuntimeError):
        client.get("/boom")
    assert 'route="/boom",status="500"' in client.get("/metrics").text


def test_json_logs_reach_uvicorn_handlers_and_quiet_httpx(monkeypatch):
    import logging

    uv = logging.getLogger("uvicorn")
    handler = logging.StreamHandler()
    uv.addHandler(handler)
    root = logging.getLogger()
    saved, level = root.handlers[:], root.level
    httpx_level = logging.getLogger("httpx").level
    monkeypatch.setattr(obs, "_json_logging_set", False)
    try:
        _app(json_logs=True)
        assert isinstance(handler.formatter, obs.JsonFormatter)
        assert logging.getLogger("httpx").level == logging.WARNING
    finally:
        uv.removeHandler(handler)
        root.handlers[:] = saved
        root.setLevel(level)
        logging.getLogger("httpx").setLevel(httpx_level)


def test_traces_url():
    assert obs._traces_url("http://c:4318") == "http://c:4318/v1/traces"
    assert obs._traces_url("http://c:4318/v1/traces/") == "http://c:4318/v1/traces"


@pytest.fixture(autouse=True)
def _reset_instrumentation():
    yield
    from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor

    if HTTPXClientInstrumentor().is_instrumented_by_opentelemetry:
        HTTPXClientInstrumentor().uninstrument()
