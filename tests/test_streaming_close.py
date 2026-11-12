"""Abandoned streams are closed right away (no garbage collection), end to end."""

import asyncio
import json

import httpx

from askncu.api.main import app
from askncu.chat import answer as answer_module
from askncu.chat.answer import answer
from askncu.config import Settings
from askncu_core.clients.llm import LLMClient
from askncu_core.schemas import StoredChunk
from askncu_core.streaming import aiter_closing

CHUNKS = [StoredChunk("d:1:0", "Refunds in 30 days.", "Hostel SOP", "h.pdf", "pdf", 1, 0.8)]


def test_aiter_closing_closes_on_early_aclose():
    closed = []

    def gen():
        try:
            yield 1
            yield 2
        finally:
            closed.append(True)

    async def run():
        it = aiter_closing(gen())
        assert await it.__anext__() == 1
        await it.aclose()

    asyncio.run(run())
    assert closed == [True]


def test_aiter_closing_yields_everything_and_closes_on_completion():
    closed = []

    def gen():
        try:
            yield from (1, 2, 3)
        finally:
            closed.append(True)

    async def run():
        return [x async for x in aiter_closing(gen())]

    assert asyncio.run(run()) == [1, 2, 3]
    assert closed == [True]


def test_aiter_closing_closes_when_the_task_is_cancelled():
    import threading
    import time

    closed = []
    entered = threading.Event()
    release = threading.Event()

    def gen():
        try:
            yield 1
            entered.set()  # the worker thread is now inside the second step
            release.wait(30)
            yield 2
        finally:
            closed.append(True)

    async def run():
        it = aiter_closing(gen())
        assert await it.__anext__() == 1
        task = asyncio.ensure_future(it.__anext__())
        deadline = time.monotonic() + 30
        while not entered.is_set():  # wait for the step to be in flight; no fixed sleep
            assert time.monotonic() < deadline
            await asyncio.sleep(0.001)
        task.cancel()
        release.set()  # let the in-flight step finish so close() can take the lock
        try:
            await task
        except asyncio.CancelledError:
            pass

    asyncio.run(run())
    assert closed == [True]


def test_answer_closes_the_llm_stream_when_the_consumer_stops(settings):
    closed = []

    class Stream:
        finish_reason = "stop"
        provider = "gemini"

        def __iter__(self):
            try:
                yield "Hello "
                yield "[1]"
            finally:
                closed.append(True)

    events = answer("refund?", retriever=lambda q: CHUNKS, stream_chat=lambda m: Stream(),
                    settings=settings)  # fmt: skip
    assert next(events)["type"] == "delta"
    events.close()
    assert closed == [True]


def test_remote_stream_closes_the_http_response_on_early_stop():
    closed = []

    class Body(httpx.SyncByteStream):
        def __iter__(self):
            yield b'{"type":"delta","text":"a"}\n'
            yield b'{"type":"delta","text":"b"}\n'

        def close(self):
            closed.append(True)

    http = httpx.Client(
        base_url="http://llm",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, stream=Body())),
    )
    it = iter(LLMClient(client=http).stream_chat([{"role": "user", "content": "q"}]))
    assert next(it) == "a"
    it.close()
    assert closed == [True]


def test_remote_stream_provider_comes_from_the_header():
    def handler(request):
        body = b'{"type":"delta","text":"a"}\n{"type":"error","kind":"error"}\n'
        return httpx.Response(200, content=body, headers={"x-llm-provider": "groq"})

    http = httpx.Client(base_url="http://llm", transport=httpx.MockTransport(handler))
    stream = LLMClient(client=http).stream_chat([])
    try:
        list(stream)
    except Exception:
        pass
    assert stream.provider == "groq"  # known even though the stream failed


def test_chat_sse_disconnect_closes_the_answer_generator(monkeypatch):
    """Client hangs up after the first SSE event: the answer generator (and so the
    llm stream under it) is closed immediately."""
    closed = []

    def fake_answer(question, history):
        try:
            yield {"type": "delta", "text": "Hi"}
            yield {"type": "delta", "text": " there"}
        finally:
            closed.append(True)

    monkeypatch.setattr(answer_module, "answer", fake_answer)
    body = json.dumps({"question": "hi"}).encode()

    async def run():
        sent = []
        disconnect = asyncio.Event()
        delivered = []

        async def receive():
            if not delivered:
                delivered.append(True)
                return {"type": "http.request", "body": body, "more_body": False}
            await disconnect.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("body"):
                disconnect.set()

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "path": "/chat", "raw_path": b"/chat", "query_string": b"",
            "headers": [(b"content-type", b"application/json")], "scheme": "http",
            "server": ("t", 80), "client": ("t", 1),
        }  # fmt: skip
        await asyncio.wait_for(app(scope, receive, send), 60)
        return sent

    sent = asyncio.run(run())
    assert closed == [True]
    first = next(m for m in sent if m["type"] == "http.response.body" and m.get("body"))
    assert first["body"] == b'data: {"type": "delta", "text": "Hi"}\n\n'  # unchanged format


def test_chat_read_timeout_outlasts_the_service_worst_case():
    s = Settings(_env_file=None)
    assert s.llm_read_timeout_s == 320  # Gemini ~125 s + Groq ~180 s before the first text
