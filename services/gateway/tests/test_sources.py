"""GET /sources/{doc_id}: the gateway streams a document from the documents service.

Unit tests use a mock transport under the real DocumentsClient; the contract tests run the
real documents app in process."""

import asyncio

import httpx
import pytest
from fastapi.testclient import TestClient

from askncu_core.clients.documents import DocumentsClient
from documents_service import library
from documents_service.app import create_app as create_documents_app
from documents_service.settings import Settings as DocumentsSettings
from gateway_service import clients
from gateway_service.deps import get_documents_client

from .helpers import build_app

DOC = "0123456789ab"
UPSTREAM_HEADERS = {
    "content-type": "application/pdf",
    "content-disposition": "inline; filename=\"A.pdf\"; filename*=UTF-8''A.pdf",
    "x-content-type-options": "nosniff",
    "cache-control": "no-store",
    "set-cookie": "leak=1",
    "server": "uvicorn",
}


def web_with(transport) -> TestClient:
    client = DocumentsClient("http://documents", async_transport=transport)
    app = build_app()
    app.dependency_overrides[get_documents_client] = lambda: client
    return TestClient(app)


def test_streams_body_and_passes_only_the_file_headers():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, content=b"%PDF-body", headers=UPSTREAM_HEADERS)

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{DOC}")
    assert r.status_code == 200 and r.content == b"%PDF-body"
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers["content-disposition"].startswith("inline;")
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    assert "set-cookie" not in r.headers and "server" not in r.headers
    assert seen[0].url.path == f"/v1/documents/{DOC}/file"
    assert seen[0].headers["x-askncu-internal"] == "1"


def test_anti_framing_and_the_files_sandbox_policy_both_apply():
    def handler(request):
        return httpx.Response(
            200,
            content=b"a,b",
            headers={"content-type": "text/csv", "content-security-policy": "sandbox"},
        )

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{DOC}")
    # Two policies in two headers: a browser applies both (they intersect).
    assert r.headers.get_list("content-security-policy") == ["sandbox", "frame-ancestors 'none'"]
    assert r.headers["x-frame-options"] == "DENY"


def test_the_body_is_not_buffered_and_the_upstream_is_closed():
    state = {"closed": False, "yielded": 0}

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for _ in range(3):
                state["yielded"] += 1
                yield b"x" * 10

        async def aclose(self):
            state["closed"] = True

    def handler(request):
        return httpx.Response(200, stream=Body(), headers={"content-type": "application/pdf"})

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{DOC}")
    assert r.content == b"x" * 30 and state["yielded"] == 3
    assert state["closed"] is True


def test_forwards_the_socket_peer_not_the_browsers_header():
    seen = []

    def handler(request):
        seen.append(request.headers.get("x-forwarded-for"))
        return httpx.Response(200, content=b"x", headers={"content-type": "application/pdf"})

    web_with(httpx.MockTransport(handler)).get(
        f"/sources/{DOC}", headers={"x-forwarded-for": "6.6.6.6"}
    )
    assert seen == ["testclient"]


@pytest.mark.parametrize(
    "doc_id",
    ["short", "0123456789ABC", "0123456789AB", "0123456789abc", "0123456789a.",
     "0123456789ag", "0123456789a%20"],
)  # fmt: skip
def test_invalid_ids_are_404_and_never_reach_documents(doc_id):
    def handler(request):
        raise AssertionError("must not call documents")

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{doc_id}")
    assert r.status_code == 404
    assert r.text == "This document is no longer available."
    assert r.headers["x-frame-options"] == "DENY"


@pytest.mark.parametrize("doc_id", ["..%2F..%2Fx", "%2E%2E", "a%2Fb"])
def test_encoded_slashes_never_match_the_route(doc_id):
    def handler(request):
        raise AssertionError("must not call documents")

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{doc_id}")
    assert r.status_code == 404  # the static mount's own 404


def test_unknown_document_is_a_small_plain_404():
    def handler(request):
        return httpx.Response(
            404, json={"kind": "error", "detail": "This document is no longer available."}
        )

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{DOC}")
    assert r.status_code == 404 and r.headers["content-type"].startswith("text/plain")
    assert r.text == "This document is no longer available."


@pytest.mark.parametrize("failure", ["down", "500", "html"])
def test_documents_down_or_broken_is_503(failure):
    def handler(request):
        if failure == "down":
            raise httpx.ConnectError("refused", request=request)
        if failure == "500":
            return httpx.Response(500, json={"kind": "error", "detail": "internal"})
        return httpx.Response(502, text="<html>proxy</html>")

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{DOC}")
    assert r.status_code == 503
    assert r.text == "Couldn't open the document right now. Try again in a moment."
    assert "internal" not in r.text and "<html>" not in r.text


def test_post_and_other_methods_are_not_served():
    web = web_with(httpx.MockTransport(lambda r: httpx.Response(200, content=b"x")))
    for method in ("POST", "PUT", "DELETE"):
        assert web.request(method, f"/sources/{DOC}").status_code in (404, 405)
    assert web.get("/sources/").status_code == 404
    assert web.get(f"/sources/{DOC}/extra").status_code == 404


def test_the_default_client_is_used_when_nothing_is_injected(monkeypatch):
    transport = httpx.MockTransport(
        lambda r: httpx.Response(200, content=b"ok", headers={"content-type": "text/csv"})
    )
    client = DocumentsClient("http://documents", async_transport=transport)
    monkeypatch.setattr(clients, "get_documents_client", lambda settings=None: client)
    assert TestClient(build_app()).get(f"/sources/{DOC}").content == b"ok"


# ---------------------------------------------------------------- real documents app


@pytest.fixture
def real(store, tmp_path):
    ds = DocumentsSettings(
        _env_file=None,
        data_dir=tmp_path / "data",
        sources_dir=tmp_path / "sources",
        allowed_hosts=["testserver", "documents"],
    )
    ds.sources_dir.mkdir(parents=True)
    docs_app = create_documents_app(ds, search=store)
    # A transport, not a shared AsyncClient (it would be tied to the first event loop).
    client = DocumentsClient(
        "http://documents",
        client=TestClient(docs_app),
        async_transport=httpx.ASGITransport(app=docs_app),
    )
    app = build_app()
    app.dependency_overrides[get_documents_client] = lambda: client
    yield TestClient(app), ds, store


def index(store, name):
    from documents_service.models import Chunk, doc_id_for

    doc_id = doc_id_for(name)
    store.upsert([Chunk(f"{doc_id}-1", doc_id, "Some text.", "pdf", name, "T", 1, "h")])


def test_real_documents_service_csv_download(real):
    web, ds, store = real
    path = ds.sources_dir / "1111111111111111.csv"
    body = b"Question,Answer\nWhen?,Now\n"
    path.write_bytes(body)
    index(store, path.name)
    library._update_titles(ds.sources_dir, path.name, "Fee FAQ – 2026")
    from documents_service.models import doc_id_for

    r = web.get(f"/sources/{doc_id_for(path.name)}")
    assert r.status_code == 200 and r.content == body
    assert r.headers["content-type"] == "text/csv; charset=utf-8"
    disposition = r.headers["content-disposition"]
    assert disposition.startswith("attachment;") and disposition.isascii()
    assert "Fee%20FAQ%20%E2%80%93%202026.csv" in disposition
    assert int(r.headers["content-length"]) == len(body)
    assert r.headers.get_list("content-security-policy") == ["sandbox", "frame-ancestors 'none'"]


def test_real_documents_service_pdf_and_missing(real):
    web, ds, store = real
    path = ds.sources_dir / "2222222222222222.pdf"
    path.write_bytes(b"%PDF-1.4 x")
    index(store, path.name)
    from documents_service.models import doc_id_for

    r = web.get(f"/sources/{doc_id_for(path.name)}")
    assert r.status_code == 200 and r.headers["content-disposition"].startswith("inline;")
    assert r.headers["content-type"] == "application/pdf"
    assert r.headers.get_list("content-security-policy") == ["frame-ancestors 'none'"]
    missing = web.get("/sources/ffffffffffff")
    assert missing.status_code == 404 and missing.text == "This document is no longer available."


# ---------------------------------------------------------------- safety at the edge

HTML_TYPES = ["text/html", "text/html; charset=utf-8", "image/svg+xml", "application/xhtml+xml", ""]


@pytest.mark.parametrize("content_type", HTML_TYPES)
def test_an_unexpected_upstream_type_is_never_served(content_type):
    state = {"closed": False}

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"<script>alert(1)</script>"

        async def aclose(self):
            state["closed"] = True

    def handler(request):
        headers = {"content-type": content_type} if content_type else {}
        return httpx.Response(200, stream=Body(), headers=headers)

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{DOC}")
    assert r.status_code == 503
    assert r.text == "Couldn't open the document right now. Try again in a moment."
    assert "script" not in r.text and state["closed"] is True


def test_html_with_no_other_headers_is_503_and_nothing_is_served():
    web = web_with(httpx.MockTransport(lambda r: httpx.Response(200, content=b"<html>x")))
    r = web.get(f"/sources/{DOC}")
    assert r.status_code == 503 and b"<html>" not in r.content


def test_the_gateway_adds_the_safety_headers_the_upstream_left_out():
    def handler(request):
        return httpx.Response(200, content=b"a,b", headers={"content-type": "text/csv"})

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{DOC}")
    assert r.status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["cache-control"] == "no-store"
    assert r.headers.get_list("content-security-policy")[0] == "sandbox"
    assert r.headers["content-disposition"] == "attachment"


def test_non_pdf_is_forced_to_a_download_and_keeps_the_filename():
    def handler(request):
        return httpx.Response(
            200,
            content=b"a,b",
            headers={
                "content-type": "TEXT/CSV; charset=utf-8",
                "content-disposition": 'inline; filename="x.csv"',
                "content-security-policy": "default-src *",
                "cache-control": "public, max-age=999",
                "x-content-type-options": "",
            },
        )

    r = web_with(httpx.MockTransport(handler)).get(f"/sources/{DOC}")
    assert r.headers["content-disposition"] == 'attachment; filename="x.csv"'
    assert r.headers.get_list("content-security-policy")[0] == "sandbox"
    assert r.headers["cache-control"] == "no-store"
    assert r.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(
    "media",
    [
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ],
)
def test_office_types_pass_as_sandboxed_downloads(media):
    web = web_with(
        httpx.MockTransport(
            lambda r: httpx.Response(200, content=b"PK", headers={"content-type": media})
        )
    )
    r = web.get(f"/sources/{DOC}")
    assert r.status_code == 200 and r.headers["content-type"] == media
    assert r.headers["content-disposition"] == "attachment"
    assert r.headers.get_list("content-security-policy")[0] == "sandbox"


def test_a_pdf_is_left_inline_without_a_sandbox():
    web = web_with(
        httpx.MockTransport(
            lambda r: httpx.Response(
                200, content=b"%PDF", headers={"content-type": "application/pdf"}
            )
        )
    )
    r = web.get(f"/sources/{DOC}")
    assert r.headers.get_list("content-security-policy") == ["frame-ancestors 'none'"]
    assert (
        r.headers["x-content-type-options"] == "nosniff"
        and r.headers["cache-control"] == "no-store"
    )


# ---------------------------------------------------------------- streaming


async def _drive(app, path, messages):
    """Call the ASGI app directly (httpx's ASGITransport buffers a whole body, TestClient
    too), pushing each message the app sends onto `messages`. Returns the app's exception."""
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "query_string": b"",
        "headers": [(b"host", b"testserver")],
        "client": ("127.0.0.1", 1234),
        "server": ("testserver", 80),
    }
    disconnect = asyncio.Event()

    async def receive():
        await disconnect.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        await messages.put(message)

    try:
        await app(scope, receive, send)
    except Exception as exc:  # noqa: BLE001 - the test inspects it
        return exc
    return None


def _app_with(transport):
    client = DocumentsClient("http://documents", async_transport=transport)
    app = build_app()
    app.dependency_overrides[get_documents_client] = lambda: client
    return app


def test_the_first_chunk_reaches_the_client_before_the_upstream_finishes():
    async def main():
        release = asyncio.Event()
        state = {"closed": False}

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"first"
                await release.wait()
                yield b"second"

            async def aclose(self):
                state["closed"] = True

        def handler(request):
            return httpx.Response(200, stream=Body(), headers={"content-type": "application/pdf"})

        messages: asyncio.Queue = asyncio.Queue()
        app = _app_with(httpx.MockTransport(handler))
        task = asyncio.create_task(_drive(app, f"/sources/{DOC}", messages))

        async def next_body():
            while True:
                m = await asyncio.wait_for(messages.get(), 5)
                if m["type"] == "http.response.body":
                    return m

        first = await next_body()
        assert first["body"] == b"first" and first.get("more_body") is True
        assert not release.is_set() and not task.done()  # received while upstream still open
        assert state["closed"] is False
        release.set()
        rest = []
        while True:
            m = await next_body()
            rest.append(m["body"])
            if not m.get("more_body"):
                break
        assert b"".join(rest) == b"second"
        assert await asyncio.wait_for(task, 5) is None
        assert state["closed"] is True

    asyncio.run(main())


def test_an_upstream_that_breaks_mid_stream_aborts_the_response_and_closes_upstream():
    async def main():
        state = {"closed": False}

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"partial"
                raise httpx.ReadError("connection lost")

            async def aclose(self):
                state["closed"] = True

        def handler(request):
            return httpx.Response(
                200,
                stream=Body(),
                headers={"content-type": "application/pdf", "content-length": "100"},
            )

        messages: asyncio.Queue = asyncio.Queue()
        error = await _drive(_app_with(httpx.MockTransport(handler)), f"/sources/{DOC}", messages)
        sent = []
        while not messages.empty():
            sent.append(messages.get_nowait())
        bodies = [m for m in sent if m["type"] == "http.response.body"]
        assert bodies[0]["body"] == b"partial"
        # Re-raised on purpose: the body is never ended as if it were complete.
        assert error is not None
        assert not any(m["type"] == "http.response.body" and not m.get("more_body") for m in sent)
        assert state["closed"] is True

    asyncio.run(main())


def test_file_reply_aclose_is_idempotent():
    async def main():
        closed = []

        class Body(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"x"

            async def aclose(self):
                closed.append(1)

        def handler(request):
            return httpx.Response(200, stream=Body(), headers={"content-type": "text/csv"})

        client = DocumentsClient("http://documents", async_transport=httpx.MockTransport(handler))
        reply = await client.download(DOC)
        await reply.aclose()
        await reply.aclose()
        assert closed == [1]
        # and after the body was fully read, too
        reply = await client.download(DOC)
        assert [c async for c in reply.chunks()] == [b"x"]
        await reply.aclose()
        assert closed == [1, 1]

    asyncio.run(main())
