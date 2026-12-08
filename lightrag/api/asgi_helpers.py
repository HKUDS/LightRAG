"""Primitives shared by the pure-ASGI middlewares.

Both :mod:`lightrag.api.admission_middleware` and
:mod:`lightrag.api.body_limit_middleware` answer requests before the body has
been read, which means neither can use FastAPI's request/response objects: those
only exist once the body has been parsed. They speak raw ASGI instead, and share
the small amount of machinery that entails.
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable, Optional

from fastapi import HTTPException

from lightrag.utils import logger


def header_value(scope: dict[str, Any], name: bytes) -> Optional[str]:
    """First value of a raw ASGI header, decoded, or None."""
    for key, value in scope.get("headers") or ():
        if key == name:
            try:
                return value.decode("latin-1")
            except Exception:
                return None
    return None


def bearer_token(scope: dict[str, Any]) -> Optional[str]:
    """The OAuth2 bearer token, matching how FastAPI's scheme extracts it."""
    authorization = header_value(scope, b"authorization")
    if not authorization:
        return None
    scheme, _, param = authorization.partition(" ")
    token = param.strip()
    if scheme.lower() != "bearer" or not token:
        return None
    return token


async def send_json(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    status_code: int,
    detail: str,
    extra_headers: Optional[dict[str, str]] = None,
) -> None:
    """Answer without touching ``receive()``.

    The body shape matches FastAPI's ``HTTPException`` responses so a client
    cannot tell whether a refusal came from a middleware or from a route.
    """
    body = json.dumps({"detail": detail}).encode("utf-8")
    headers = [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]
    for name, value in (extra_headers or {}).items():
        # Lowercased: HTTP/2 requires it and the ASGI spec asks apps for it, so a
        # client sees the same header name whichever protocol it arrived on.
        headers.append((name.lower().encode("latin-1"), str(value).encode("latin-1")))
    await send(
        {"type": "http.response.start", "status": status_code, "headers": headers}
    )
    await send({"type": "http.response.body", "body": body})


def body_limit_detail(limit: int) -> str:
    """The 413 detail shared by the Content-Length and mid-stream refusals."""
    return f"Request body too large. This endpoint accepts at most {limit} bytes."


class BodyLimitExceeded(HTTPException):
    """Raised inside the wrapped ``receive`` once the body ceiling is passed.

    The ASGI app is blocked on ``receive()`` when the limit trips, and raising
    is the only way to unblock it without pretending the body ended, which would
    hand the route a truncated document.

    It is an ``HTTPException`` (FastAPI's, so both FastAPI's and Starlette's
    ``except HTTPException`` match it) because FastAPI turns any other exception
    raised while it parses the body into a 400. A raw ASGI app lets it propagate
    to the middleware that installed the wrapper, which answers the same 413.

    Rule for route code: an ``except Exception`` around a body read
    (``request.json()``, ``request.body()``, ``request.form()``) must be preceded
    by ``except HTTPException: raise``, or it relabels the 413.
    """

    def __init__(self, total: int, limit: int) -> None:
        self.total = total
        super().__init__(status_code=413, detail=body_limit_detail(limit))


def limited_receive(
    receive: Callable[[], Awaitable[dict[str, Any]]],
    limit: int,
    *,
    path: str,
) -> Callable[[], Awaitable[dict[str, Any]]]:
    """Wrap ``receive`` so the body is cut off after ``limit`` bytes.

    Chunks are counted and passed straight through — nothing is buffered, so the
    limit costs O(1) memory and the streaming upload path keeps streaming.
    Content-Length is only an early-rejection hint (a client may omit or
    understate it); this counter is the actual protection.

    The refusal is logged here, once, because FastAPI may answer the 413 itself
    before the installing middleware sees the exception.
    """
    total = 0

    async def _receive() -> dict[str, Any]:
        nonlocal total
        message = await receive()
        if message.get("type") == "http.request":
            total += len(message.get("body", b"") or b"")
            if total > limit:
                logger.warning(
                    f"Rejected {path}: request body exceeded the "
                    f"{limit}-byte ceiling for this route after {total} bytes"
                )
                raise BodyLimitExceeded(total, limit)
        return message

    return _receive
