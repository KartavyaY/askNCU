"""Client for the chat service: parsed events for scripts, raw bytes for proxies.

Two ways in, both sending the internal header the chat service requires:

- `events(question, history)` (sync): the SSE stream parsed into event dicts, for the evals
  and the CLI. It never raises for a failed call: the last event is
  `{"type": "error", "message": ...}` with ERROR_MESSAGE, or BUSY_MESSAGE when the chat
  service said so (a reply whose body has `"kind": "busy"`). Specifically:
    - can't connect, timeout, dropped connection -> ERROR_MESSAGE
    - a non-2xx reply -> BUSY_MESSAGE if its `kind` is "busy", else ERROR_MESSAGE
    - a stream that ends without a `done` or `error` event, or sends a line that isn't
      valid JSON -> ERROR_MESSAGE
  The HTTP response is closed when the generator finishes or is closed early.
  Events synthesised by this client carry no `llm_called` field (unknown).
- `await open(body, headers)` (async): the raw pass-through a proxy needs. Nothing is
  parsed or buffered. It exposes the upstream status and content type; a non-2xx reply is
  read in full into `error_body` and closed. A connect/timeout failure raises
  `ServiceError("busy")`.

The async client is built per call: an `httpx.AsyncClient` is tied to the event loop it
first ran on, so one cached across loops crashes with "Event loop is closed"."""

import json
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import AsyncExitStack
from typing import Any

import anyio
import httpx

from askncu_core.chat import BUSY_MESSAGE, ERROR_MESSAGE
from askncu_core.errors import ServiceError
from askncu_core.http import INTERNAL_HEADER, kind_from_response, make_client, with_internal_header

_HEADERS = {INTERNAL_HEADER: "1"}


class ChatReply:
    """An open reply from the chat service. For a 2xx reply, iterate `chunks()` and it is
    closed when iteration ends, fails or is cancelled; otherwise call `aclose()`. For a
    non-2xx reply it is already closed and `error_body` holds the body."""

    def __init__(
        self,
        status: int,
        content_type: str | None,
        response: httpx.Response,
        stack: AsyncExitStack,
    ):
        self.status = status
        self.content_type = content_type
        self.error_body = b""
        self._response = response
        self._stack = stack

    @property
    def ok(self) -> bool:
        return 200 <= self.status < 300

    async def chunks(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._response.aiter_bytes():
                yield chunk
        except httpx.HTTPError as exc:  # dropped connection or timeout mid-stream
            raise ServiceError("busy", type(exc).__name__) from exc
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        """Close the upstream response. Safe to call twice, and shielded so it still runs
        when the task is being cancelled (the browser went away)."""
        with anyio.CancelScope(shield=True):
            await self._stack.aclose()


class ChatClient:
    """Pass `base_url` (plus timeouts) or an already-built `httpx.Client` (`client`, for
    `events`) and/or `async_client` / `async_transport` (for `open`). `read_timeout` is the
    longest silent gap allowed in a stream; it must outlast the chat service's own waits
    (search 30 s + llm 320 s)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 380.0,
    ):
        if client is None and base_url is None and async_client is None:
            raise ValueError("base_url or a client is required")
        if client is None and base_url is not None:
            client = make_client(
                base_url, connect_timeout=connect_timeout, read_timeout=read_timeout
            )
        self._client = client
        self._async_client = async_client
        self._async_transport = async_transport
        self._base_url = base_url
        self._timeout = httpx.Timeout(read_timeout, connect=connect_timeout)

    # ------------------------------------------------------------------ sync events

    def events(
        self, question: str, history: list[dict[str, str]] | None = None
    ) -> Iterator[dict[str, Any]]:
        if self._client is None:
            raise ValueError("a sync client or base_url is required for events()")
        payload = {"question": question, "history": history or []}
        finished = False  # saw a done / error event
        try:
            with self._client.stream(
                "POST", "/chat", json=payload, headers=_HEADERS, timeout=self._timeout
            ) as resp:
                kind = kind_from_response(resp)
                if kind is not None:
                    yield _error_event(BUSY_MESSAGE if kind == "busy" else ERROR_MESSAGE)
                    return
                for line in resp.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        event = json.loads(line[5:])
                        etype = event["type"]
                    except (ValueError, KeyError, TypeError):
                        break  # bad line: report below
                    yield event
                    if etype in ("done", "error"):
                        finished = True
                        break
        except httpx.HTTPError:
            yield _error_event(ERROR_MESSAGE)
            return
        if not finished:
            yield _error_event(ERROR_MESSAGE)

    # ------------------------------------------------------------------ async proxy

    async def open(self, body: bytes, headers: Mapping[str, str] | None = None) -> ChatReply:
        """POST `body` (sent as is) to /chat and return the open reply. `headers` are added
        to the internal header (a proxy passes `X-Forwarded-For` and the content type)."""
        send = with_internal_header(headers)
        stack = AsyncExitStack()
        try:
            if self._async_client is not None:
                client = self._async_client
            else:
                client = await stack.enter_async_context(
                    httpx.AsyncClient(
                        base_url=self._base_url or "http://chat",
                        timeout=self._timeout,
                        transport=self._async_transport,
                    )
                )
            resp = await stack.enter_async_context(
                client.stream("POST", "/chat", content=body, headers=send)
            )
            reply = ChatReply(resp.status_code, resp.headers.get("content-type"), resp, stack)
            if not reply.ok:
                reply.error_body = await resp.aread()
                await stack.aclose()
            return reply
        except httpx.HTTPError as exc:
            await stack.aclose()
            raise ServiceError("busy", type(exc).__name__) from exc
        except BaseException:
            await stack.aclose()
            raise


def _error_event(message: str) -> dict[str, Any]:
    return {"type": "error", "message": message}
