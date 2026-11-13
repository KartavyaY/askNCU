"""Client for the documents service: list, upload, delete and re-index."""

from collections.abc import AsyncIterator, Mapping
from typing import Any
from urllib.parse import quote

import httpx

from askncu_core.errors import ERROR_KINDS, ErrorKind, ServiceError
from askncu_core.http import INTERNAL_HEADER, make_client, with_internal_header

UNAVAILABLE = "The documents service is unavailable. Try again in a moment."


class DocumentsError(ServiceError):
    """A documents call failed. `status` and `detail` are what the admin page should be
    shown: the service's own (its `detail` is an admin-safe message), or 503 plus a friendly
    text when the service can't be reached or sent something that isn't its error format."""

    def __init__(self, kind: ErrorKind, status: int, detail: str, why: str = ""):
        super().__init__(kind, detail)
        self.status = status
        self.detail = detail
        self.why = why  # for logs only; never shown to the admin


def _unavailable(why: str) -> DocumentsError:
    return DocumentsError("busy", 503, UNAVAILABLE, why)


def _error_for(resp: httpx.Response) -> DocumentsError:
    """The service's `{kind, detail}` reply, kept as is. A reply without a known kind and a
    string detail (a proxy error, a restarting service, FastAPI's own 422) counts as
    unavailable."""
    try:
        body = resp.json()
    except (ValueError, httpx.StreamError):
        body = None
    if isinstance(body, dict):
        kind, detail = body.get("kind"), body.get("detail")
        if isinstance(kind, str) and kind in ERROR_KINDS and isinstance(detail, str):
            return DocumentsError(kind, resp.status_code, detail)  # type: ignore[arg-type]
    return _unavailable(f"documents service replied {resp.status_code}")


_HEADERS = {INTERNAL_HEADER: "1"}


def _path_segment(value: str) -> str:
    # Dots too: httpx would collapse a ".." segment into the parent path.
    return quote(value, safe="").replace(".", "%2E")


class DocumentsClient:
    """Pass `base_url` (plus timeouts) or already-built clients: an `httpx.Client` for the
    sync calls and an `httpx.AsyncClient` for the streamed upload (tests hand in a
    `TestClient` / an `AsyncClient` over `ASGITransport`). A `client` without `async_client`
    also needs `base_url`, which the per-upload client is built with.

    `read_timeout` is for list, re-index and re-index status (quick calls). `write_timeout`
    is for delete and upload: a delete waits for the documents service's own calls to the
    search service (5 + 30 s to list ids, 5 + 600 s to delete), so it must outlast them.
    Every request carries the internal header the documents service requires."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        async_transport: httpx.AsyncBaseTransport | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 30.0,
        write_timeout: float = 660.0,
    ):
        if client is None:
            if base_url is None:
                raise ValueError("base_url or client is required")
            client = make_client(
                base_url,
                connect_timeout=connect_timeout,
                read_timeout=read_timeout,
                headers=_HEADERS,
            )
        elif base_url is None and async_client is None:
            raise ValueError("base_url or async_client is required with client")
        self._client = client
        self._async_client = async_client
        self._async_transport = async_transport
        self._base_url = base_url
        self._timeout = httpx.Timeout(read_timeout, connect=connect_timeout)
        self._write_timeout = httpx.Timeout(write_timeout, connect=connect_timeout)

    def _request(
        self,
        method: str,
        url: str,
        *,
        write: bool = False,
        headers: Mapping[str, str] | None = None,
    ) -> Any:
        # The internal header always wins over a caller's header of the same name.
        kw: dict[str, Any] = {"headers": with_internal_header(headers)}
        if write:
            kw["timeout"] = self._write_timeout
        try:
            resp = self._client.request(method, url, **kw)
        except httpx.HTTPError as exc:
            raise _unavailable(type(exc).__name__) from exc
        return self._json(resp)

    @staticmethod
    def _json(resp: httpx.Response) -> dict[str, Any]:
        if not resp.is_success:
            raise _error_for(resp)
        try:
            body = resp.json()
        except ValueError as exc:
            raise _unavailable("bad reply") from exc
        if not isinstance(body, dict):
            raise _unavailable("bad reply")
        return body

    def documents(self, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        """`{documents, indexer, max_upload_mb, allowed}`, as the service sent it.
        Every method takes optional extra request `headers` (a proxy's `X-Forwarded-For`)."""
        return self._request("GET", "/v1/documents", headers=headers)

    def delete(self, doc_id: str, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        return self._request(
            "DELETE", f"/v1/documents/{_path_segment(doc_id)}", write=True, headers=headers
        )

    def reindex(self, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        """Start a re-index, or queue one if a run is going: `{started, queued, indexer}`."""
        return self._request("POST", "/v1/reindex", headers=headers)

    def reindex_status(self, headers: Mapping[str, str] | None = None) -> dict[str, Any]:
        return self._request("GET", "/v1/reindex", headers=headers)

    async def upload(
        self,
        filename: str,
        body: AsyncIterator[bytes],
        content_length: str | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        """Stream `body` to the service without buffering it. `content_length` (the
        browser's declared length) is forwarded when it is all digits, so the service can
        refuse an oversized file before reading it and httpx doesn't use chunked encoding.

        If the service refuses early and closes the connection while we are still writing,
        the reply may never arrive: that shows as "unavailable". Only transport errors are
        caught: an error raised by `body` itself (the browser went away) propagates."""
        send = with_internal_header(headers)
        if content_length and content_length.isdigit():
            send["content-length"] = content_length
        # A fresh AsyncClient per upload unless one was injected: an AsyncClient is tied to
        # the event loop it first ran on, and uploads are rare enough not to need pooling.
        own = self._async_client is None
        client = self._async_client or httpx.AsyncClient(
            base_url=self._base_url or "",
            timeout=self._write_timeout,
            transport=self._async_transport,
        )
        try:
            resp = await client.post(
                "/v1/documents", params={"filename": filename}, content=body, headers=send
            )
        except httpx.HTTPError as exc:
            raise _unavailable(type(exc).__name__) from exc
        finally:
            if own:
                await client.aclose()
        return self._json(resp)
