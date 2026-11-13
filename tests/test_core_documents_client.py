import asyncio
import json

import httpx
import pytest

from askncu_core.clients.documents import UNAVAILABLE, DocumentsClient, DocumentsError


def _client(handler, async_handler=None) -> DocumentsClient:
    return DocumentsClient(
        client=httpx.Client(base_url="http://d", transport=httpx.MockTransport(handler)),
        async_client=httpx.AsyncClient(
            base_url="http://d", transport=httpx.MockTransport(async_handler or handler)
        ),
    )


def test_sync_calls_return_the_json_and_use_the_right_routes():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.raw_path.decode()))
        return httpx.Response(200, json={"ok": True})

    c = _client(handler)
    assert c.documents() == {"ok": True}
    assert c.reindex() == {"ok": True}
    assert c.reindex_status() == {"ok": True}
    assert c.delete("abc123") == {"ok": True}
    assert seen == [
        ("GET", "/v1/documents"),
        ("POST", "/v1/reindex"),
        ("GET", "/v1/reindex"),
        ("DELETE", "/v1/documents/abc123"),
    ]


def test_delete_ids_are_one_path_segment_even_for_dots_and_slashes():
    seen = []

    def handler(request):
        seen.append(request.url.raw_path.decode())
        return httpx.Response(200, json={})

    c = _client(handler)
    for bad in ("..", ".", "../x", "a/b"):
        c.delete(bad)
    assert seen == [
        "/v1/documents/%2E%2E",
        "/v1/documents/%2E",
        "/v1/documents/%2E%2E%2Fx",
        "/v1/documents/a%2Fb",
    ]


@pytest.mark.parametrize(
    "status,body,kind",
    [
        (409, {"kind": "busy", "detail": "Re-indexing is in progress."}, "busy"),
        (404, {"kind": "error", "detail": "Document not found."}, "error"),
        (413, {"kind": "error", "detail": "Files can be at most 20 MB."}, "error"),
    ],
)
def test_service_errors_keep_status_and_detail(status, body, kind):
    c = _client(lambda request: httpx.Response(status, json=body))
    with pytest.raises(DocumentsError) as exc:
        c.delete("x")
    assert (exc.value.kind, exc.value.status, exc.value.detail) == (kind, status, body["detail"])
    assert isinstance(exc.value, Exception) and exc.value.kind == kind


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(502, text="<html>Bad gateway</html>"),
        httpx.Response(500, json={"detail": "oops"}),  # no kind
        httpx.Response(404, json={"kind": "weird", "detail": "x"}),  # unknown kind
        httpx.Response(422, json={"kind": "error", "detail": [{"loc": ["query"], "msg": "x"}]}),
        httpx.Response(503, json={"kind": "busy"}),  # no detail
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=["not", "a", "dict"]),
    ],
)
def test_replies_without_a_known_kind_and_detail_count_as_unavailable(response):
    c = _client(lambda request: response)
    with pytest.raises(DocumentsError) as exc:
        c.documents()
    assert (exc.value.kind, exc.value.status, exc.value.detail) == ("busy", 503, UNAVAILABLE)


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
def test_transport_errors_and_timeouts_are_unavailable(error):
    def handler(request):
        raise error

    with pytest.raises(DocumentsError) as exc:
        _client(handler).reindex()
    assert (exc.value.kind, exc.value.status, exc.value.detail) == ("busy", 503, UNAVAILABLE)
    assert type(error).__name__ in exc.value.why


def _chunks(*parts):
    async def gen():
        for p in parts:
            yield p

    return gen()


def test_upload_streams_the_body_and_forwards_a_numeric_content_length():
    seen = {}

    async def handler(request):
        seen["url"] = request.url
        seen["headers"] = request.headers
        seen["body"] = await request.aread()
        return httpx.Response(200, json={"ok": True, "doc_id": "d1", "file": "f.pdf"})

    c = _client(lambda r: httpx.Response(500), handler)
    out = asyncio.run(c.upload("Hostel Rules.pdf", _chunks(b"%PDF-", b"abc"), "8"))
    assert out == {"ok": True, "doc_id": "d1", "file": "f.pdf"}
    assert seen["url"].params["filename"] == "Hostel Rules.pdf"
    assert seen["body"] == b"%PDF-abc"
    assert seen["headers"]["content-length"] == "8"
    assert "transfer-encoding" not in seen["headers"]


def test_upload_without_a_usable_content_length_uses_chunked_encoding():
    seen = []

    async def handler(request):
        await request.aread()
        seen.append(request.headers)
        return httpx.Response(200, json={})

    c = _client(lambda r: httpx.Response(500), handler)
    for declared in (None, "", "12abc", "-1"):
        asyncio.run(c.upload("a.pdf", _chunks(b"x"), declared))
    assert all("content-length" not in h for h in seen)
    assert all(h["transfer-encoding"] == "chunked" for h in seen)


def test_upload_rejection_keeps_status_and_detail():
    async def handler(request):
        await request.aread()
        return httpx.Response(409, json={"kind": "error", "detail": 'Already uploaded as "A".'})

    c = _client(lambda r: httpx.Response(500), handler)
    with pytest.raises(DocumentsError) as exc:
        asyncio.run(c.upload("a.pdf", _chunks(b"x")))
    assert (exc.value.status, exc.value.detail) == (409, 'Already uploaded as "A".')


@pytest.mark.parametrize("error", [httpx.WriteError("broken pipe"), httpx.ConnectError("refused")])
def test_upload_connection_closed_by_the_service_is_unavailable(error):
    async def handler(request):
        raise error

    c = _client(lambda r: httpx.Response(500), handler)
    with pytest.raises(DocumentsError) as exc:
        asyncio.run(c.upload("a.pdf", _chunks(b"x")))
    assert (exc.value.status, exc.value.detail) == (503, UNAVAILABLE)


def test_an_error_from_the_body_itself_is_not_hidden_as_unavailable():
    """The browser went away mid-upload: that is not the documents service's fault."""

    class Gone(Exception):
        pass

    async def body():
        yield b"%PDF-"
        raise Gone

    async def handler(request):
        await request.aread()
        return httpx.Response(200, json={})

    c = _client(lambda r: httpx.Response(500), handler)
    with pytest.raises(Gone):
        asyncio.run(c.upload("a.pdf", body()))


def test_requires_a_url_or_client():
    with pytest.raises(ValueError):
        DocumentsClient()


def test_request_bodies_are_json_serialisable_shape():
    # the sync methods send no body; make sure nothing sneaks one in
    def handler(request):
        assert request.content == b""
        return httpx.Response(200, json=json.loads("{}"))

    c = _client(handler)
    c.reindex()
    c.delete("x")


# ------------------------------------------------- internal header, timeouts, own upload client


def test_every_request_sends_the_internal_header():
    from askncu_core.http import INTERNAL_HEADER

    seen = []

    def handler(request):
        seen.append((request.method, request.headers.get(INTERNAL_HEADER)))
        return httpx.Response(200, json={})

    async def ahandler(request):
        await request.aread()
        return handler(request)

    # injected clients without default headers: the client must add it per request
    c = _client(handler, ahandler)
    c.documents()
    c.reindex()
    c.reindex_status()
    c.delete("x")
    asyncio.run(c.upload("a.pdf", _chunks(b"%PDF-")))
    assert [h for _, h in seen] == ["1"] * 5 and len(seen) == 5


def test_a_built_sync_client_also_has_it_as_a_default_header():
    from askncu_core.http import INTERNAL_HEADER

    c = DocumentsClient("http://d")
    assert c._client.headers[INTERNAL_HEADER] == "1"


async def _chunks(*parts):
    for p in parts:
        yield p


def test_client_without_base_url_or_async_client_is_refused():
    http = httpx.Client(base_url="http://d", transport=httpx.MockTransport(lambda r: None))
    with pytest.raises(ValueError):
        DocumentsClient(client=http)
    DocumentsClient(client=http, base_url="http://d")  # fine
    DocumentsClient(client=http, async_client=httpx.AsyncClient(base_url="http://d"))  # fine too


def test_uploads_in_separate_event_loops_each_use_a_fresh_closed_client(monkeypatch):
    """Regression: an AsyncClient cached across asyncio.run calls crashed with 'Event loop
    is closed'. Each upload builds its own client from base_url and closes it."""
    built = []
    real = httpx.AsyncClient

    def spy(*a, **kw):
        c = real(*a, **kw)
        built.append(c)
        return c

    monkeypatch.setattr(httpx, "AsyncClient", spy)

    async def handler(request):
        await request.aread()
        return httpx.Response(200, json={"ok": True, "file": request.url.params["filename"]})

    http = httpx.Client(base_url="http://d", transport=httpx.MockTransport(lambda r: None))
    c = DocumentsClient(
        client=http, base_url="http://d", async_transport=httpx.MockTransport(handler)
    )
    assert asyncio.run(c.upload("a.pdf", _chunks(b"%PDF-1"))) == {"ok": True, "file": "a.pdf"}
    assert asyncio.run(c.upload("b.pdf", _chunks(b"%PDF-2"))) == {"ok": True, "file": "b.pdf"}
    assert len(built) == 2 and built[0] is not built[1]
    assert all(b.is_closed for b in built)


def test_own_upload_client_is_closed_after_a_failure_too(monkeypatch):
    built = []
    real = httpx.AsyncClient

    def spy(*a, **kw):
        c = real(*a, **kw)
        built.append(c)
        return c

    monkeypatch.setattr(httpx, "AsyncClient", spy)

    def refuse(request):
        raise httpx.ConnectError("refused")

    c = DocumentsClient("http://d", async_transport=httpx.MockTransport(refuse))
    with pytest.raises(DocumentsError):
        asyncio.run(c.upload("a.pdf", _chunks(b"%PDF-")))
    assert built[0].is_closed


def test_read_and_write_timeouts_are_separate():
    c = DocumentsClient("http://d", connect_timeout=2, read_timeout=11, write_timeout=222)
    assert c._client.timeout.read == 11 and c._timeout.read == 11
    assert c._write_timeout.read == 222 and c._write_timeout.connect == 2

    seen = {}

    def handler(request):
        seen[request.method] = request.extensions["timeout"]["read"]
        return httpx.Response(200, json={})

    mock = DocumentsClient(
        client=httpx.Client(
            base_url="http://d", transport=httpx.MockTransport(handler), timeout=11
        ),
        base_url="http://d",
        read_timeout=11,
        write_timeout=222,
    )
    mock.documents()
    mock.reindex()
    assert seen == {"GET": 11, "POST": 11}
    mock.delete("x")
    assert seen["DELETE"] == 222


def test_extra_headers_are_sent_on_every_call_and_the_internal_header_wins():
    from askncu_core.http import INTERNAL_HEADER

    seen = []

    def handler(request):
        seen.append((request.headers.get("x-forwarded-for"), request.headers.get(INTERNAL_HEADER)))
        return httpx.Response(200, json={})

    async def ahandler(request):
        await request.aread()
        return handler(request)

    c = _client(handler, ahandler)
    h = {"X-Forwarded-For": "10.1.2.3", INTERNAL_HEADER: "0"}
    c.documents(headers=h)
    c.reindex(headers=h)
    c.reindex_status(headers=h)
    c.delete("x", headers=h)
    asyncio.run(c.upload("a.pdf", _chunks(b"%PDF-"), "5", headers=h))
    assert seen == [("10.1.2.3", "1")] * 5


# ------------------------------------------------------------------ download


def _run(coro):
    return asyncio.run(coro)


async def _drain(reply):
    return b"".join([c async for c in reply.chunks()])


def test_download_streams_the_body_and_exposes_status_and_headers():
    seen = []

    def handler(request):
        seen.append((request.method, request.url.raw_path.decode(), request.headers))
        return httpx.Response(
            200, content=b"%PDF-body", headers={"content-disposition": 'inline; filename="a.pdf"'}
        )

    async def go():
        reply = await DocumentsClient(
            "http://d", async_transport=httpx.MockTransport(handler)
        ).download(
            "abc123def456", headers={"x-forwarded-for": "10.0.0.7", "X-AskNCU-Internal": "0"}
        )
        return reply.status, reply.headers["content-disposition"], await _drain(reply)

    status, disposition, body = _run(go())
    assert (status, body) == (200, b"%PDF-body")
    assert disposition == 'inline; filename="a.pdf"'
    method, path, headers = seen[0]
    assert (method, path) == ("GET", "/v1/documents/abc123def456/file")
    assert headers["x-askncu-internal"] == "1"  # always set, whatever the caller sent
    assert headers["x-forwarded-for"] == "10.0.0.7"


def test_download_id_is_one_path_segment():
    seen = []

    def handler(request):
        seen.append(request.url.raw_path.decode())
        return httpx.Response(200, content=b"x")

    async def go():
        c = DocumentsClient("http://d", async_transport=httpx.MockTransport(handler))
        for bad in ("..", "a/b", "../x"):
            await (await c.download(bad)).aclose()

    _run(go())
    assert seen == [
        "/v1/documents/%2E%2E/file",
        "/v1/documents/a%2Fb/file",
        "/v1/documents/%2E%2E%2Fx/file",
    ]


def test_download_404_raises_with_the_services_status_and_detail():
    def handler(request):
        return httpx.Response(
            404, json={"kind": "error", "detail": "This document is no longer available."}
        )

    with pytest.raises(DocumentsError) as err:
        _run(
            DocumentsClient("http://d", async_transport=httpx.MockTransport(handler)).download("x")
        )
    assert (err.value.status, err.value.kind) == (404, "error")
    assert err.value.detail == "This document is no longer available."


def test_download_unknown_error_body_counts_as_unavailable():
    def handler(request):
        return httpx.Response(502, text="<html>bad gateway</html>")

    with pytest.raises(DocumentsError) as err:
        _run(
            DocumentsClient("http://d", async_transport=httpx.MockTransport(handler)).download("x")
        )
    assert (err.value.status, err.value.kind, err.value.detail) == (503, "busy", UNAVAILABLE)


def test_download_transport_error_is_503_unavailable():
    def handler(request):
        raise httpx.ConnectError("refused", request=request)

    with pytest.raises(DocumentsError) as err:
        _run(
            DocumentsClient("http://d", async_transport=httpx.MockTransport(handler)).download("x")
        )
    assert (err.value.status, err.value.detail) == (503, UNAVAILABLE)


def test_download_builds_a_client_per_call_so_it_works_on_a_new_event_loop():
    c = DocumentsClient(
        "http://d",
        async_transport=httpx.MockTransport(lambda r: httpx.Response(200, content=b"ok")),
    )
    for _ in range(2):  # two asyncio.run() calls = two event loops
        assert _run(_drain_download(c)) == b"ok"


async def _drain_download(c):
    return await _drain(await c.download("x"))


def test_download_oversized_error_body_counts_as_unavailable_and_is_not_read_whole():
    read = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(1000):  # 1000 x 1 KB, far more than the cap
                read.append(1)
                yield b"x" * 1024

        async def aclose(self):
            pass

    def handler(request):
        return httpx.Response(404, stream=Body())

    async def run():
        c = DocumentsClient("http://d", async_transport=httpx.MockTransport(handler))
        with pytest.raises(DocumentsError) as exc:
            await c.download("x")
        return exc.value

    err = asyncio.run(run())
    assert err.status == 503 and err.kind == "busy" and err.detail == UNAVAILABLE
    assert len(read) <= 70  # stopped soon after 64 KB
