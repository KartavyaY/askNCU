"""The assembled gateway: the default app, route order, no metrics, no catch-all proxy."""

import json

import httpx
import pytest
from fastapi.testclient import TestClient

from gateway_service import clients
from gateway_service.app import app as default_app

from .helpers import build_app, make_settings


def test_default_app_serves_pages_and_never_metrics():
    client = TestClient(default_app)
    assert client.get("/metrics").status_code == 404
    assert client.get("/").status_code == 200  # static mount works
    assert client.get("/admin").status_code == 200


def test_metrics_are_never_served_whatever_the_environment_says(monkeypatch):
    for name in ("METRICS_ENABLED", "GATEWAY_METRICS_ENABLED"):
        monkeypatch.setenv(name, "true")
    app = build_app(make_settings())
    client = TestClient(app)
    assert client.get("/metrics").status_code == 404
    assert client.get("/metrics/").status_code == 404
    assert app.state.observability_service == "gateway"
    assert "/metrics" not in {getattr(r, "path", None) for r in app.routes}


def test_chat_sse_streams_through_the_real_app(monkeypatch):
    from askncu_core.clients.chat import ChatClient

    lines = [
        {"type": "delta", "text": "Hi"},
        {"type": "delta", "text": " there"},
        {
            "type": "done", "answer": "Hi there", "sources": [], "verified": True,
            "truncated": False, "no_match": False,
        },
    ]  # fmt: skip
    body = "".join(f"data: {json.dumps(e)}\n\n" for e in lines).encode()
    transport = httpx.MockTransport(lambda request: httpx.Response(200, content=body))
    chat = ChatClient("http://chat", async_transport=transport)
    monkeypatch.setattr(clients, "get_chat_client", lambda settings=None: chat)
    client = TestClient(build_app())
    r = client.post("/chat", json={"question": "hi"})
    assert r.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(x[6:]) for x in r.text.splitlines() if x.startswith("data: ")]
    assert [e["type"] for e in events] == ["delta", "delta", "done"]
    assert r.headers["x-frame-options"] == "DENY"


@pytest.mark.parametrize(
    "path",
    [
        "/metrics",
        "/ready",
        "/v1/info",
        "/v1/search",
        "/v1/chunks",
        "/v1/documents",
        "/v1/reindex",
        "/v1/chat/stream",
        "/v1/feedback",
        "/search",
        "/chunks",
        "/count",
        "/documents",
        "/admin/api/metrics",
        "/admin/v1/documents",
        "/sources",
        "/sources/",
        "/sources/0123456789ab/file",
        "/v1/documents/0123456789ab/file",
        "/documents/0123456789ab/file",
    ],
)
@pytest.mark.parametrize("method", ["GET", "POST", "PUT", "DELETE"])
def test_there_is_no_catch_all_proxy(method, path):
    """An internal route is never reachable through the gateway. Every client is a refusing
    stub (see conftest), so reaching any service would raise instead of returning."""
    web = TestClient(build_app())
    r = web.request(method, path, content=b"{}")
    # 404 from the static mount, 405 for a method it doesn't serve, 401/403 for /admin/*
    # (no session): never a proxied reply.
    assert r.status_code in (401, 403, 404, 405), (method, path, r.status_code)
    assert "chunks" not in r.text and "secret" not in r.text


def test_api_routes_win_over_the_static_mount():
    web = TestClient(build_app())
    assert web.get("/health").json()["status"] in ("ok", "degraded")
    assert web.get("/admin/api/session").json() == {"configured": False, "signed_in": False}
    assert web.post("/feedback", json={}).status_code == 422
    assert web.get("/admin").status_code == 200


def test_every_response_has_the_anti_framing_headers_even_errors():
    web = TestClient(build_app())
    for method, url in (("GET", "/nope"), ("POST", "/nope"), ("GET", "/admin/api/documents")):
        r = web.request(method, url)
        assert r.headers["x-frame-options"] == "DENY", url
        assert r.headers["content-security-policy"] == "frame-ancestors 'none'", url


def test_observability_is_set_up_for_the_gateway_without_metrics():
    app = build_app(make_settings(log_json=False))
    assert app.state.observability_service == "gateway"


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_no_api_docs_on_the_network_facing_gateway(path):
    assert TestClient(build_app()).get(path).status_code == 404


@pytest.mark.parametrize("path", ["/", "/app.js", "/lib.js", "/app.css"])
def test_web_files_are_revalidated_so_updates_show_at_once(path):
    r = TestClient(build_app()).get(path)
    assert r.status_code == 200
    assert r.headers["cache-control"] == "no-cache"
    assert "etag" in r.headers
    # a matching ETag gives 304, so revalidating costs almost nothing
    again = TestClient(build_app()).get(path, headers={"if-none-match": r.headers["etag"]})
    assert again.status_code == 304
