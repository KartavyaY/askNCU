"""ChatClient: parsed events (sync) and the raw pass-through (async), over MockTransport."""

import asyncio
import json

import httpx
import pytest

from askncu_core.chat import BUSY_MESSAGE, ERROR_MESSAGE
from askncu_core.clients.chat import ChatClient
from askncu_core.errors import ServiceError
from askncu_core.http import INTERNAL_HEADER

DELTA = {"type": "delta", "text": "Hi"}
DONE = {"type": "done", "answer": "Hi", "sources": [], "verified": False, "truncated": False,
        "no_match": False, "provider": "gemini", "llm_called": True}  # fmt: skip


def sse(*events) -> bytes:
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


def sync_client(handler) -> ChatClient:
    http = httpx.Client(base_url="http://chat", transport=httpx.MockTransport(handler))
    return ChatClient(client=http)


def test_events_parses_the_stream_and_sends_the_request():
    seen = {}

    def handler(request: httpx.Request):
        seen["headers"], seen["body"], seen["url"] = request.headers, request.content, request.url
        return httpx.Response(200, content=sse(DELTA, DONE))

    history = [{"role": "user", "content": "hello"}]
    events = list(sync_client(handler).events("refund?", history))
    assert events == [DELTA, DONE]
    assert seen["url"].path == "/chat" and seen["headers"][INTERNAL_HEADER.lower()] == "1"
    assert json.loads(seen["body"]) == {"question": "refund?", "history": history}


def test_events_without_history_sends_an_empty_list():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, content=sse(DONE))

    list(sync_client(handler).events("q"))
    assert seen["body"]["history"] == []


def test_events_ignores_blank_and_comment_lines():
    body = b": keep-alive\n\n" + sse(DELTA) + b"\n" + sse(DONE)
    events = list(sync_client(lambda r: httpx.Response(200, content=body)).events("q"))
    assert events == [DELTA, DONE]


@pytest.mark.parametrize(
    ("make", "message"),
    [
        (lambda r: (_ for _ in ()).throw(httpx.ConnectError("refused")), ERROR_MESSAGE),
        (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("slow")), ERROR_MESSAGE),
        (lambda r: httpx.Response(422, json={"kind": "error", "detail": []}), ERROR_MESSAGE),
        (lambda r: httpx.Response(500, text="boom"), BUSY_MESSAGE),  # no kind: counts as busy
        (lambda r: httpx.Response(503, json={"kind": "busy", "detail": "x"}), BUSY_MESSAGE),
        (lambda r: httpx.Response(502, json={"kind": "error", "detail": "x"}), ERROR_MESSAGE),
        (lambda r: httpx.Response(200, content=sse(DELTA)), ERROR_MESSAGE),  # ended early
        (lambda r: httpx.Response(200, content=b"data: {not json\n\n"), ERROR_MESSAGE),
        (lambda r: httpx.Response(200, content=b'data: {"no": "type"}\n\n'), ERROR_MESSAGE),
    ],
    ids=[
        "down",
        "timeout",
        "422",
        "500",
        "503-busy",
        "502-error",
        "early-end",
        "bad-json",
        "no-type",
    ],
)
def test_events_failures_end_with_one_error_event(make, message):
    events = list(sync_client(make).events("q"))
    assert events[-1] == {"type": "error", "message": message}
    assert sum(e["type"] == "error" for e in events) == 1


def test_events_stops_at_the_first_done_or_error_and_keeps_the_events_fields():
    err = {"type": "error", "message": BUSY_MESSAGE, "llm_called": True}
    events = list(
        sync_client(lambda r: httpx.Response(200, content=sse(DELTA, err, DONE))).events("q")
    )
    assert events == [DELTA, err]  # the service's own error event is passed on as is


def test_events_closes_the_response_when_the_consumer_stops_early():
    closed = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield sse(DELTA)
            yield sse(DONE)

        def close(self):
            closed.append(True)

    gen = sync_client(lambda r: httpx.Response(200, stream=Body())).events("q")
    assert next(gen) == DELTA
    gen.close()
    assert closed == [True]


def test_events_closes_the_response_after_the_last_event():
    closed = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield sse(DELTA, DONE)
            yield sse({"type": "delta", "text": "never read"})

        def close(self):
            closed.append(True)

    assert len(list(sync_client(lambda r: httpx.Response(200, stream=Body())).events("q"))) == 2
    assert closed == [True]


def test_client_needs_a_base_url_or_a_client():
    with pytest.raises(ValueError):
        ChatClient()


# ---------------------------------------------------------------------- async pass-through


def async_client(handler) -> ChatClient:
    return ChatClient("http://chat", async_transport=httpx.MockTransport(handler))


def test_open_streams_raw_bytes_with_status_and_headers():
    seen = {}
    parts = [b'data: {"type": "delta", ', b'"text": "Hi"}\n\n']

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            for p in parts:
                yield p

    def handler(request: httpx.Request):
        seen["headers"], seen["body"] = request.headers, request.content
        return httpx.Response(200, stream=Body(), headers={"content-type": "text/event-stream"})

    async def run():
        reply = await async_client(handler).open(
            b'{"question": "q"}',
            {"x-forwarded-for": "10.0.0.5", "content-type": "application/json"},
        )
        assert reply.ok and reply.status == 200 and reply.content_type == "text/event-stream"
        return [c async for c in reply.chunks()]

    assert asyncio.run(run()) == parts  # untouched, in the upstream's own chunking
    assert seen["body"] == b'{"question": "q"}'
    assert seen["headers"]["x-forwarded-for"] == "10.0.0.5"
    assert seen["headers"][INTERNAL_HEADER.lower()] == "1"


def test_open_a_caller_cannot_override_the_internal_header():
    seen = {}

    def handler(request):
        seen.update(request.headers)
        return httpx.Response(200, content=b"")

    asyncio.run(async_client(handler).open(b"{}", {INTERNAL_HEADER: "0"}))
    assert seen[INTERNAL_HEADER.lower()] == "1"


def test_open_non_2xx_exposes_status_and_body_and_is_already_closed():
    closed = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"kind": "error", "detail": []}'

        async def aclose(self):
            closed.append(True)

    async def run():
        client = async_client(
            lambda r: httpx.Response(
                422, stream=Body(), headers={"content-type": "application/json"}
            )
        )
        return await client.open(b"{}")

    reply = asyncio.run(run())
    assert not reply.ok and reply.status == 422
    assert reply.content_type == "application/json"
    assert reply.error_body == b'{"kind": "error", "detail": []}'
    assert closed == [True]


@pytest.mark.parametrize("exc", [httpx.ConnectError("x"), httpx.ReadTimeout("x")])
def test_open_transport_failure_is_busy(exc):
    def handler(request):
        raise exc

    with pytest.raises(ServiceError) as caught:
        asyncio.run(async_client(handler).open(b"{}"))
    assert caught.value.kind == "busy"


def test_open_closes_the_response_when_the_consumer_stops_early():
    closed = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"one"
            yield b"two"

        async def aclose(self):
            closed.append(True)

    async def run():
        reply = await async_client(lambda r: httpx.Response(200, stream=Body())).open(b"{}")
        chunks = reply.chunks()
        assert await chunks.__anext__() == b"one"
        await chunks.aclose()
        assert closed == [True]  # at once, not at loop shutdown

    asyncio.run(run())


def test_open_reply_aclose_without_iterating_and_twice():
    closed = []

    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"one"

        async def aclose(self):
            closed.append(True)

    async def run():
        reply = await async_client(lambda r: httpx.Response(200, stream=Body())).open(b"{}")
        await reply.aclose()
        await reply.aclose()

    asyncio.run(run())
    assert closed == [True]


def test_open_mid_stream_failure_is_busy():
    class Body(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b"one"
            raise httpx.ReadError("dropped")

    async def run():
        reply = await async_client(lambda r: httpx.Response(200, stream=Body())).open(b"{}")
        return [c async for c in reply.chunks()]

    with pytest.raises(ServiceError) as caught:
        asyncio.run(run())
    assert caught.value.kind == "busy"


def test_open_builds_a_client_per_call_so_separate_event_loops_work():
    client = async_client(lambda r: httpx.Response(200, content=b"x"))

    async def once():
        reply = await client.open(b"{}")
        return [c async for c in reply.chunks()]

    assert asyncio.run(once()) == [b"x"]
    assert asyncio.run(once()) == [b"x"]  # a second loop: no cached AsyncClient to break


def test_open_with_an_injected_async_client_leaves_it_open():
    http = httpx.AsyncClient(
        base_url="http://chat", transport=httpx.MockTransport(lambda r: httpx.Response(200))
    )

    async def run():
        reply = await ChatClient(async_client=http).open(b"{}")
        [c async for c in reply.chunks()]
        assert not http.is_closed
        await http.aclose()

    asyncio.run(run())
