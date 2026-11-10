import re

from fastapi.testclient import TestClient

from askncu.api.main import app

client = TestClient(app)


def test_root_serves_chat_page():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "askNCU" in r.text
    assert 'src="app.js"' in r.text


def test_static_assets_served():
    assert client.get("/app.js").status_code == 200
    assert client.get("/lib.js").status_code == 200
    for svg in ("/ncu-logo.svg", "/favicon.svg"):
        r = client.get(svg)
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("image/svg+xml")
    assert client.get("/app.css").status_code == 200


def test_api_routes_win_over_static_mount():
    assert client.get("/health").json() == {"status": "ok"}
    # POST /chat still reaches the API (validation error), not the static mount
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
