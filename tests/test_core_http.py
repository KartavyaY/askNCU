import httpx

from askncu_core.http import kind_from_exception, kind_from_response, make_client


def _client(handler):
    return make_client("http://svc", transport=httpx.MockTransport(handler))


def test_client_has_base_url_and_timeouts():
    c = make_client("http://svc", connect_timeout=2, read_timeout=9)
    assert str(c.base_url).startswith("http://svc")
    assert c.timeout.connect == 2
    assert c.timeout.read == 9


def test_success_has_no_kind():
    c = _client(lambda r: httpx.Response(200, json={"ok": True}))
    assert kind_from_response(c.get("/x")) is None


def test_known_kinds_pass_through():
    for kind in ("busy", "blocked", "unreadable", "unavailable", "error"):
        c = _client(lambda r, k=kind: httpx.Response(422, json={"kind": k}))
        assert kind_from_response(c.get("/x")) == kind


def test_unknown_or_missing_kind_is_busy():
    bodies = [
        httpx.Response(502, text="<html>bad gateway</html>"),
        httpx.Response(500, json={"kind": "weird"}),
        httpx.Response(422, json={"detail": []}),
        httpx.Response(503, json=["x"]),
    ]
    for resp in bodies:
        assert kind_from_response(resp) == "busy"


def test_transport_errors_and_timeouts_are_busy():
    def boom(request):
        raise httpx.ConnectError("down")

    def slow(request):
        raise httpx.ReadTimeout("slow")

    for handler in (boom, slow):
        try:
            _client(handler).get("/x")
        except httpx.HTTPError as exc:
            assert kind_from_exception(exc) == "busy"
        else:
            raise AssertionError("expected an error")
    assert kind_from_exception(ValueError("x")) == "error"


def test_streamed_error_response_is_read_first():
    c = _client(lambda r: httpx.Response(422, json={"kind": "blocked"}))
    with c.stream("GET", "/x") as resp:
        assert kind_from_response(resp) == "blocked"
    c = _client(lambda r: httpx.Response(502, text="bad gateway"))
    with c.stream("GET", "/x") as resp:
        assert kind_from_response(resp) == "busy"


def test_4xx_without_kind_is_busy():
    assert kind_from_response(httpx.Response(404, json={"detail": "x"})) == "busy"


def test_error_kinds_match_the_literal():
    from typing import get_args

    from askncu_core.errors import ERROR_KINDS, ErrorKind

    assert ERROR_KINDS == get_args(ErrorKind)


class _AsyncBody(httpx.AsyncByteStream):
    def __init__(self, data: bytes):
        self._data = data

    async def __aiter__(self):
        yield self._data


def test_async_streamed_error_response_keeps_its_kind():
    import asyncio

    from askncu_core.http import akind_from_response

    resp = httpx.Response(503, stream=_AsyncBody(b'{"kind": "blocked"}'))
    assert asyncio.run(akind_from_response(resp)) == "blocked"
    ok = httpx.Response(200, stream=_AsyncBody(b"{}"))
    assert asyncio.run(akind_from_response(ok)) is None


def test_sync_reader_on_async_stream_is_busy_not_a_crash():
    resp = httpx.Response(503, stream=_AsyncBody(b'{"kind": "blocked"}'))
    assert kind_from_response(resp) == "busy"


def test_internal_guard_requires_the_header_on_changes_and_checks_the_host():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from askncu_core.http import INTERNAL_HEADER, add_internal_guard

    app = FastAPI()
    add_internal_guard(app, ["testserver"])

    @app.get("/g")
    def read():
        return {"ok": True}

    @app.post("/p")
    def change():
        return {"ok": True}

    client = TestClient(app)
    assert client.get("/g").status_code == 200  # reads need no header
    r = client.post("/p")
    assert r.status_code == 403
    assert r.json() == {"kind": "error", "detail": "Missing internal request header."}
    assert client.post("/p", headers={INTERNAL_HEADER: "1"}).status_code == 200
    assert client.post("/p", headers={INTERNAL_HEADER: "yes"}).status_code == 403
    evil = TestClient(app, base_url="http://evil.example")
    assert evil.get("/g").status_code == 400  # host check runs first
    assert evil.post("/p").status_code == 400


def test_bad_host_is_a_json_400_with_kind_error_and_is_logged(caplog):
    import logging

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from askncu_core.http import add_internal_guard

    app = FastAPI()
    add_internal_guard(app, ["testserver"])

    @app.get("/g")
    def read():
        return {"ok": True}

    evil = TestClient(app, base_url="http://evil.example:8002")
    with caplog.at_level(logging.WARNING, logger="askncu.http"):
        r = evil.get("/g", headers={"cookie": "secret=1"})
    assert r.status_code == 400
    assert r.json() == {"kind": "error", "detail": "Invalid host header."}
    assert "evil.example" in caplog.text
    assert "secret" not in caplog.text


def test_with_internal_header_wins_whatever_the_caller_casing():
    from askncu_core.http import INTERNAL_HEADER, with_internal_header

    h = with_internal_header({"x-askncu-internal": "0", "X-Forwarded-For": "10.0.0.1"})
    assert h.get_list(INTERNAL_HEADER) == ["1"]
    assert h["x-forwarded-for"] == "10.0.0.1"
    assert with_internal_header(None).get_list(INTERNAL_HEADER) == ["1"]
