import re

from fastapi.testclient import TestClient

from .helpers import WEB_DIR, build_app

client = TestClient(build_app())


def test_root_serves_chat_page():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "askNCU" in r.text
    assert 'src="app.js?v=' in r.text and 'src="lib.js?v=' in r.text


def test_static_assets_served():
    assert client.get("/app.js").status_code == 200
    assert client.get("/lib.js").status_code == 200
    for svg in ("/ncu-logo.svg", "/favicon.svg"):
        r = client.get(svg)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("image/svg+xml")
    assert client.get("/app.css").status_code == 200


def test_api_routes_win_over_static_mount(monkeypatch):
    import httpx

    from askncu_core.clients.chat import ChatClient
    from gateway_service import clients

    reply = httpx.Response(422, json={"kind": "error", "detail": []})
    chat = ChatClient("http://chat", async_transport=httpx.MockTransport(lambda r: reply))
    monkeypatch.setattr(clients, "get_chat_client", lambda settings=None: chat)
    assert client.get("/health").json()["status"] == "degraded"  # no service answers
    # POST /chat still reaches the API (the chat service's validation error), not the static mount
    assert client.post("/chat", json={"question": " "}).status_code == 422


def test_page_makes_no_external_requests():
    for name in (
        "/",
        "/app.js",
        "/lib.js",
        "/app.css",
        "/ncu-logo.svg",
        "/favicon.svg",
        "/admin",
        "/admin.js",
        "/admin.css",
    ):
        body = client.get(name).text.replace("http://www.w3.org/2000/svg", "")
        assert "http://" not in body
        assert "https://" not in body
        assert not re.search(r"""(src|href)\s*=\s*["']?//""", body)  # protocol-relative
        assert "@import" not in body
        assert not re.search(r"url\(\s*['\"]?(https?:)?//", body)


def test_feedback_reaches_api_not_static_mount():
    assert client.post("/feedback", json={}).status_code == 422


def test_chat_page_treats_413_like_422():
    """The /chat status check is inline in app.js (not testable code), so guard the source:
    an over-size request must show the "too long" notice, not leave the tab stuck."""
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert "response.status === 422 || response.status === 413" in js


def test_a_page_error_is_not_reported_as_a_network_problem():
    """A JS error after the server replied (e.g. a stale cached lib.js) must not show the
    "Couldn't reach askNCU" network notice: guard the source, as for the status check."""
    js = (WEB_DIR / "app.js").read_text(encoding="utf-8")
    assert "reached = true;" in js
    assert "} else if (reached) {" in js
    assert "couldn't show this answer. Reload the page" in js


def test_versioned_asset_urls_are_served():
    for url in ("/app.js?v=2", "/lib.js?v=2", "/app.css?v=2", "/admin.js?v=2", "/admin.css?v=2"):
        assert client.get(url).status_code == 200, url
