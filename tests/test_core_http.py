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
