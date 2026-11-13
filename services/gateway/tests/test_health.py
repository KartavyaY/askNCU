"""The combined /health: every service's own /health, probed concurrently."""

import asyncio
import time

import httpx
import pytest
from fastapi.testclient import TestClient

from .helpers import build_app, make_settings

PORTS = {8001: "chat", 8003: "search", 8002: "llm", 8004: "documents", 8005: "feedback"}
ALL_OK = {name: "ok" for name in PORTS.values()}


def probe(handler, **settings) -> dict:
    """GET /health with `handler(service_name, request)` standing in for the network."""

    async def serve(request: httpx.Request) -> httpx.Response:
        # only the health routes are ever probed; search is probed on /ready
        assert request.url.path == ("/ready" if PORTS[request.url.port] == "search" else "/health")
        return await handler(PORTS[request.url.port], request)

    app = build_app(make_settings(**settings), health_transport=httpx.MockTransport(serve))
    r = TestClient(app).get("/health")
    assert r.status_code == 200  # a down service never makes the gateway's own health fail
    return r.json()


async def ok(name, request):
    return httpx.Response(200, json={"status": "ok"})


def test_all_services_up():
    assert probe(ok) == {"status": "ok", "services": ALL_OK}


@pytest.mark.parametrize(
    "failure",
    [
        pytest.param(lambda r: httpx.ConnectError("refused", request=r), id="refused"),
        pytest.param(lambda r: httpx.ReadTimeout("slow", request=r), id="timeout"),
        pytest.param(lambda r: httpx.Response(500, text="boom"), id="500"),
        pytest.param(lambda r: httpx.Response(404, text="nope"), id="404"),
        pytest.param(lambda r: httpx.Response(400, text="Invalid host header"), id="bad-host"),
    ],
)
def test_one_service_down_is_degraded(failure):
    async def handler(name, request):
        if name != "llm":
            return await ok(name, request)
        out = failure(request)
        if isinstance(out, Exception):
            raise out
        return out

    body = probe(handler)
    assert body == {"status": "degraded", "services": {**ALL_OK, "llm": "down"}}


def test_everything_down():
    async def handler(name, request):
        raise httpx.ConnectError("refused", request=request)

    body = probe(handler)
    assert body["status"] == "degraded"
    assert body["services"] == {name: "down" for name in PORTS.values()}


def test_a_hanging_service_is_cut_off_at_the_timeout_and_services_run_concurrently():
    async def handler(name, request):
        if name == "search":
            await asyncio.sleep(30)  # never answers
        else:
            await asyncio.sleep(0.2)
        return await ok(name, request)

    started = time.monotonic()
    body = probe(handler, health_timeout_s=0.5)
    elapsed = time.monotonic() - started
    assert body["services"] == {**ALL_OK, "search": "down"}
    assert elapsed < 1.5  # sequential probing would take 4 x 0.2 + 0.5 and more


def test_probes_use_the_configured_urls():
    seen = []

    async def serve(request):
        seen.append(str(request.url))
        return httpx.Response(200)

    settings = make_settings(
        chat_url="http://chat:1",
        search_url="http://search:2/",
        llm_url="http://llm:3",
        documents_url="http://documents:4",
        feedback_url="http://feedback:5",
    )
    app = build_app(settings, health_transport=httpx.MockTransport(serve))
    assert TestClient(app).get("/health").json()["status"] == "ok"
    assert sorted(seen) == [
        "http://chat:1/health",
        "http://documents:4/health",
        "http://feedback:5/health",
        "http://llm:3/health",
        "http://search:2/ready",
    ]


def test_health_needs_no_session_and_hides_service_details():
    async def handler(name, request):
        return httpx.Response(200, json={"status": "ok", "detail": "secret-internal"})

    app = build_app(health_transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    r = TestClient(app).get("/health")
    assert set(r.json()) == {"status", "services"}
    assert "secret" not in r.text


def test_search_is_down_while_its_model_loads():
    """search answers /health (liveness) at once but /ready only after the model loaded."""

    async def handler(name, request):
        if name == "search":
            return httpx.Response(503, json={"status": "loading"})
        return httpx.Response(200)

    body = probe(handler)
    assert body["status"] == "degraded"
    assert body["services"]["search"] == "down"
