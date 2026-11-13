"""Client for the feedback service."""

from collections.abc import Mapping
from typing import Any, Literal

import httpx

from askncu_core.errors import ServiceError
from askncu_core.feedback import FeedbackIn
from askncu_core.http import (
    kind_from_exception,
    kind_from_response,
    make_client,
    with_internal_header,
)


class FeedbackClient:
    """Pass `base_url` (plus timeouts) or an already-built `httpx.Client`
    (tests hand in a `TestClient` wrapping the service app)."""

    def __init__(
        self,
        base_url: str | None = None,
        *,
        client: httpx.Client | None = None,
        connect_timeout: float = 5.0,
        read_timeout: float = 5.0,
    ):
        if client is None:
            if base_url is None:
                raise ValueError("base_url or client is required")
            client = make_client(
                base_url, connect_timeout=connect_timeout, read_timeout=read_timeout
            )
        self._client = client

    def _request(self, method: str, url: str, **kw: Any) -> Any:
        kw["headers"] = with_internal_header(kw.get("headers"))
        try:
            resp = self._client.request(method, url, **kw)
        except httpx.HTTPError as exc:
            raise ServiceError(kind_from_exception(exc), type(exc).__name__) from exc
        kind = kind_from_response(resp)
        if kind is not None:
            raise ServiceError(kind, f"feedback service replied {resp.status_code}")
        try:
            return resp.json()
        except ValueError as exc:
            raise ServiceError("busy", "feedback service sent a bad reply") from exc

    def save(self, item: FeedbackIn, headers: Mapping[str, str] | None = None) -> int:
        """`headers`: optional extra request headers (a proxy's `X-Forwarded-For`)."""
        body = self._request(
            "POST", "/feedback", json=item.model_dump(mode="json"), headers=dict(headers or {})
        )
        try:
            return int(body["id"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ServiceError("busy", "feedback service sent a bad reply") from exc

    def recent(
        self,
        rating: Literal["up", "down", "all"] = "down",
        limit: int = 50,
        headers: Mapping[str, str] | None = None,
    ) -> list[dict]:
        body = self._request(
            "GET",
            "/feedback",
            params={"rating": rating, "limit": limit},
            headers=dict(headers or {}),
        )
        try:
            return list(body["feedback"])
        except (KeyError, TypeError) as exc:
            raise ServiceError("busy", "feedback service sent a bad reply") from exc
