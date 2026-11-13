"""Abandoned streams are closed right away (no garbage collection), end to end."""

import asyncio

import httpx

from askncu_core.clients.llm import LLMClient
from askncu_core.streaming import aiter_closing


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
