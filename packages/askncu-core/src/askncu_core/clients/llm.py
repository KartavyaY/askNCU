"""Client for the llm service: chat streaming, image transcription, provider info."""

import base64
import json
from collections.abc import Iterator
from typing import Any, Protocol

import httpx

from askncu_core.errors import LLMBlockedError, LLMBusyError, LLMError, ServiceError
from askncu_core.http import INTERNAL_HEADER, kind_from_exception, kind_from_response, make_client

_HEADERS = {INTERNAL_HEADER: "1"}

Messages = list[dict[str, str]]


class TextStream(Protocol):
    """What `answer()` needs from a stream: text deltas, then these attributes."""

    finish_reason: str | None
    provider: str | None

    def __iter__(self) -> Iterator[str]: ...


def _error_body(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
    except (ValueError, httpx.StreamError):
        return {}
    return body if isinstance(body, dict) else {}


class RemoteLLMStream:
    """Iterate for text deltas. The HTTP request opens on the first iteration and is
    closed when the stream ends. `finish_reason`, `provider` and `model` come from the
    final `done` line."""

    def __init__(self, client: httpx.Client, messages: Messages):
        self._client = client
        self._messages = messages
        self.finish_reason: str | None = None
        self.provider: str | None = None
        self.model: str | None = None

    def __iter__(self) -> Iterator[str]:
        try:
            with self._client.stream(
                "POST",
                "/v1/chat/stream",
                json={"messages": self._messages},
                headers=_HEADERS,
            ) as resp:
                kind = kind_from_response(resp)
                if kind is not None:
                    msg = f"llm service replied {resp.status_code} ({kind})"
                    raise (LLMBusyError(msg) if kind == "busy" else LLMError(msg))
                # The service names the answering provider in a header, so it is known
                # even if the stream later fails.
                self.provider = resp.headers.get("x-llm-provider") or self.provider
                done = False
                for line in resp.iter_lines():
                    if not line.strip():
                        continue
                    try:
                        event = json.loads(line)
                        kind_of_event = event["type"]
                    except (ValueError, KeyError, TypeError) as exc:
                        raise LLMBusyError("llm service sent a bad stream line") from exc
                    if kind_of_event == "delta":
                        yield str(event.get("text", ""))
                    elif kind_of_event == "done":
                        self.finish_reason = event.get("finish_reason")
                        self.provider = event.get("provider")
                        self.model = event.get("model")
                        done = True
                    elif kind_of_event == "error":
                        msg = f"llm stream failed ({event.get('kind')})"
                        raise (LLMBusyError(msg) if event.get("kind") == "busy" else LLMError(msg))
                if not done:
                    raise LLMBusyError("llm stream ended early")
        except httpx.HTTPError as exc:  # timeouts, refused, dropped connection
            raise LLMBusyError(f"llm service unreachable: {type(exc).__name__}") from exc


class LLMClient:
    """Pass `base_url` (plus timeouts) or an already-built `httpx.Client`
    (tests hand in a `TestClient` wrapping the service app)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 120.0,
    ):
        if client is None:
            if base_url is None:
                raise ValueError("base_url or client is required")
            client = make_client(
                base_url, connect_timeout=connect_timeout, read_timeout=read_timeout
            )
        self._client = client

    def stream_chat(self, messages: Messages) -> RemoteLLMStream:
        return RemoteLLMStream(self._client, messages)

    def transcribe(self, png: bytes, prompt: str) -> str:
        """Read a page image. Everything that isn't a clear "blocked" or "unreadable"
        counts as busy, so the page is retried next run and never cached as unreadable."""
        payload = {"png_b64": base64.b64encode(png).decode("ascii"), "prompt": prompt}
        try:
            resp = self._client.post("/v1/transcribe", json=payload, headers=_HEADERS)
        except httpx.HTTPError as exc:
            raise LLMBusyError(f"llm service unreachable: {type(exc).__name__}") from exc
        kind = kind_from_response(resp)
        if kind is None:
            try:
                return str(resp.json()["text"])
            except (ValueError, KeyError, TypeError) as exc:
                raise LLMBusyError("llm service sent a bad reply") from exc
        if kind == "blocked":
            raise LLMBlockedError(str(_error_body(resp).get("reason", "unknown")))
        if kind == "unreadable":
            raise LLMError("page could not be read")
        raise LLMBusyError(f"llm service replied {resp.status_code} ({kind})")

    def info(self) -> dict[str, Any]:
        try:
            resp = self._client.get("/v1/info")
        except httpx.HTTPError as exc:
            raise ServiceError(kind_from_exception(exc), type(exc).__name__) from exc
        kind = kind_from_response(resp)
        if kind is not None:
            raise ServiceError(kind, f"llm service replied {resp.status_code}")
        try:
            body = resp.json()
        except ValueError as exc:
            raise ServiceError("busy", "llm service sent a bad reply") from exc
        if not isinstance(body, dict):
            raise ServiceError("busy", "llm service sent a bad reply")
        return body
