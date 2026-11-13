"""Client for the search service: retrieval plus the index operations ingest and admin need."""

import dataclasses
from typing import Any
from urllib.parse import quote

import httpx

from askncu_core.errors import ServiceError
from askncu_core.http import (
    kind_from_exception,
    kind_from_response,
    with_internal_header,
)
from askncu_core.schemas import Chunk, DocSummary, Retrieval, StoredChunk

_STORED = {f.name for f in dataclasses.fields(StoredChunk)}
_SUMMARY = {f.name for f in dataclasses.fields(DocSummary)}


def _stored(d: dict) -> StoredChunk:
    return StoredChunk(**{k: v for k, v in d.items() if k in _STORED})


class SearchClient:
    """Pass `base_url` (plus timeouts) or an already-built `httpx.Client` (tests hand in a
    `TestClient` wrapping the service app). Reads use `read_timeout`; writes use the longer
    `write_timeout` because embedding on a CPU can be slow."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 30.0,
        write_timeout: float = 600.0,
    ):
        if client is None:
            if base_url is None:
                raise ValueError("base_url or client is required")
            client = httpx.Client(
                base_url=base_url, timeout=httpx.Timeout(read_timeout, connect=connect_timeout)
            )
        self._client = client
        self._write_timeout = write_timeout

    def _request(self, method: str, url: str, *, write: bool = False, **kw: Any) -> Any:
        if write:
            kw["timeout"] = httpx.Timeout(self._write_timeout, connect=5.0)
        # Our header always wins; the search service refuses changes without it.
        kw["headers"] = with_internal_header(kw.get("headers"))
        try:
            resp = self._client.request(method, url, **kw)
        except httpx.HTTPError as exc:
            raise ServiceError(kind_from_exception(exc), type(exc).__name__) from exc
        kind = kind_from_response(resp)
        if kind is not None:
            raise ServiceError(kind, f"search service replied {resp.status_code}")
        try:
            return resp.json()
        except ValueError as exc:
            raise ServiceError("busy", "search service sent a bad reply") from exc

    @staticmethod
    def _get(body: Any, key: str) -> Any:
        try:
            return body[key]
        except (KeyError, TypeError) as exc:
            raise ServiceError("busy", "search service sent a bad reply") from exc

    # ---------------------------------------------------------------- retrieval

    def search(self, question: str, keyword_top_n: int | None = None) -> Retrieval:
        payload: dict[str, Any] = {"question": question}
        if keyword_top_n is not None:
            payload["keyword_top_n"] = keyword_top_n
        body = self._request("POST", "/v1/search", json=payload)
        try:
            return Retrieval(
                chunks=[_stored(c) for c in body["chunks"]],
                best_score=body["best_score"],
                nearest=tuple(_stored(c) for c in body["nearest"]),
            )
        except (KeyError, TypeError) as exc:
            raise ServiceError("busy", "search service sent a bad reply") from exc

    # ------------------------------------------------------------ index (store-shaped)

    def count(self) -> int:
        return int(self._get(self._request("GET", "/v1/count"), "count"))

    def hashes_for_doc(self, doc_id: str) -> dict[str, str]:
        body = self._request("GET", f"/v1/docs/{quote(doc_id, safe='')}/hashes")
        return dict(self._get(body, "hashes"))

    def documents(self) -> dict[str, DocSummary]:
        docs = self._get(self._request("GET", "/v1/docs"), "docs")
        try:
            return {
                k: DocSummary(**{f: v for f, v in d.items() if f in _SUMMARY})
                for k, d in docs.items()
            }
        except (TypeError, AttributeError) as exc:
            raise ServiceError("busy", "search service sent a bad reply") from exc

    def doc_ids(self) -> set[str]:
        return set(self.documents())

    def upsert(self, chunks: list[Chunk]) -> None:
        """The service embeds the texts itself."""
        if not chunks:
            return
        payload = {"chunks": [dataclasses.asdict(c) for c in chunks]}
        self._request("PUT", "/v1/chunks", json=payload, write=True)

    def delete_ids(self, ids: list[str]) -> None:
        if ids:
            self._request("POST", "/v1/chunks/delete", json={"ids": list(ids)}, write=True)

    def delete_doc(self, doc_id: str) -> None:
        self._request("DELETE", f"/v1/docs/{quote(doc_id, safe='')}", write=True)

    def info(self) -> dict[str, Any]:
        body = self._request("GET", "/v1/info")
        if not isinstance(body, dict):
            raise ServiceError("busy", "search service sent a bad reply")
        return body
