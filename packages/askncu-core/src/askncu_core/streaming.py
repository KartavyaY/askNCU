"""Run a blocking iterator inside an async response body, and always close it."""

import threading
from collections.abc import AsyncIterator, Iterator
from typing import Any

import anyio
from starlette.concurrency import run_in_threadpool

_DONE = object()


async def aiter_closing(iterator: Iterator[Any]) -> AsyncIterator[Any]:
    """Yield the items of a sync `iterator` without blocking the event loop.

    When the consumer stops early (the client disconnected and the response task was
    cancelled, or `aclose()` was called), `iterator.close()` runs right away instead of
    waiting for garbage collection. A lock keeps close() from running while a step is
    still in flight in a worker thread."""
    lock = threading.Lock()

    def step() -> Any:
        with lock:
            try:
                return next(iterator)
            except StopIteration:
                return _DONE

    def close() -> None:
        with lock:
            closer = getattr(iterator, "close", None)
            if closer is not None:
                closer()

    try:
        while True:
            item = await run_in_threadpool(step)
            if item is _DONE:
                return
            yield item
    finally:
        with anyio.CancelScope(shield=True):
            await run_in_threadpool(close)
