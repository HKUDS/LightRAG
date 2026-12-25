"""Writes the security event of a request once its status is known."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from .admission_middleware import ADMISSION_PATHS
from .security_events import (
    SECURITY_EVENT_KEY,
    SECURITY_PRINCIPAL_KEY,
    SecurityEvent,
    security_logger,
)
from .utils_api import get_route_path

# Every route that can refuse new pipeline work. All are literal paths, so the
# path is also the route template.
_REFUSABLE_PATHS = (*ADMISSION_PATHS, "/documents/scan", "/documents/reprocess_failed")
_REFUSAL_REASONS = {429: "capacity", 503: "unavailable"}


class SecurityLogMiddleware:
    """Emit at most one event per request. Installed outermost, and only when
    ``SECURITY_LOG_FILE`` is set."""

    def __init__(self, app, *, api_prefix: str = "") -> None:
        self.app = app
        self._api_prefix = api_prefix

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        scope.setdefault("state", {})

        async def _send(message) -> None:
            if message["type"] == "http.response.start":
                self._write(scope, message["status"])
            await send(message)

        await self.app(scope, receive, _send)

    def _write(self, scope: dict[str, Any], status: int) -> None:
        state = scope["state"]
        path = get_route_path(scope, self._api_prefix)
        refusable = scope["method"] == "POST" and path in _REFUSABLE_PATHS
        event = state.get(SECURITY_EVENT_KEY)
        if event is None:
            if not refusable or status not in _REFUSAL_REASONS:
                return
            event = SecurityEvent(
                "admission_refused",
                _REFUSAL_REASONS[status],
                state.get(SECURITY_PRINCIPAL_KEY),
                path,
            )
        client = scope.get("client")
        # Ban tools match this line with an anchored pattern: the order of the
        # keys is part of the format documented in docs/ReverseProxySecurity.md.
        security_logger.info(
            json.dumps(
                {
                    "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                    "event": event.event,
                    "client_ip": client[0] if client else None,
                    "principal": event.principal,
                    "method": scope["method"],
                    "route": event.route or (path if refusable else None),
                    "status": status,
                    "reason": event.reason,
                }
            )
        )
