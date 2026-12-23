"""Security events recorded on the ASGI scope and written as JSON lines.

The code that refuses a credential knows why; only the finished response knows
the status. So the refusal is recorded on ``scope["state"]`` here and written
by :class:`lightrag.api.security_log_middleware.SecurityLogMiddleware` when the
response starts, which also keeps it to one event per request.

This module is dependency-free so the auth code can import it without a cycle.
"""

from __future__ import annotations

import logging
import logging.handlers
import os
from typing import Any, MutableMapping, NamedTuple, Optional

# Not "lightrag.security": the gunicorn post_fork hook gives every "lightrag.*"
# logger the handlers of the main log.
security_logger = logging.getLogger("lightrag_security")

SECURITY_EVENT_KEY = "lightrag_security_event"
SECURITY_PRINCIPAL_KEY = "lightrag_security_principal"

API_KEY_PRINCIPAL = "api_key"
GUEST_PRINCIPAL = "guest"


class SecurityEvent(NamedTuple):
    event: str
    reason: str
    principal: Optional[str]
    route: Optional[str]


def record_security_event(
    scope: MutableMapping[str, Any],
    event: str,
    *,
    reason: str,
    principal: Optional[str] = None,
) -> None:
    """Record what this request is refused for.

    The route template is read here because a middleware between the server and
    the router may copy the scope, so the outer one never sees ``route``.
    """
    scope.setdefault("state", {})[SECURITY_EVENT_KEY] = SecurityEvent(
        event, reason, principal, getattr(scope.get("route"), "path", None)
    )


def record_principal(scope: MutableMapping[str, Any], principal: str) -> None:
    """Record who an accepted request belongs to."""
    scope.setdefault("state", {})[SECURITY_PRINCIPAL_KEY] = principal


def configure_security_log(path: Optional[str]) -> None:
    """Write security events to ``path``, or nowhere when it is empty.

    The file is reopened when it is moved, so logrotate owns its size and
    retention. The size-based handler of the main log does not fit here: with
    several gunicorn workers the others keep writing to the rotated file, which
    a ban tool no longer reads.
    """
    for handler in security_logger.handlers[:]:
        security_logger.removeHandler(handler)
        handler.close()
    security_logger.propagate = False
    if not path:
        return
    path = os.path.abspath(path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    security_logger.addHandler(
        logging.handlers.WatchedFileHandler(path, encoding="utf-8")
    )
    security_logger.setLevel(logging.INFO)
