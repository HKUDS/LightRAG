"""Thin async REST client and JSON CLI for ``lightrag-server``.

This package must not import from ``lightrag.api`` at runtime so client-only
installations stay free of FastAPI and the server stack.
"""

from lightrag.client.client import (
    DEFAULT_SERVER_URL,
    DEFAULT_TIMEOUT_SECONDS,
    DOC_STATUSES,
    QUERY_MODES,
    RETRIEVE_MODES,
    SORT_DIRECTIONS,
    SORT_FIELDS,
    LightRAGAPIError,
    LightRAGClient,
    LightRAGClientConfig,
    LightRAGConfigError,
    LightRAGConnectionError,
    LightRAGValidationError,
)

__all__ = [
    "DEFAULT_SERVER_URL",
    "DEFAULT_TIMEOUT_SECONDS",
    "DOC_STATUSES",
    "QUERY_MODES",
    "RETRIEVE_MODES",
    "SORT_DIRECTIONS",
    "SORT_FIELDS",
    "LightRAGAPIError",
    "LightRAGClient",
    "LightRAGClientConfig",
    "LightRAGConfigError",
    "LightRAGConnectionError",
    "LightRAGValidationError",
]
