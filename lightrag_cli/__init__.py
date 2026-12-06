"""Thin async REST client and JSON CLI for ``lightrag-server``.

This package must never import ``lightrag`` (or FastAPI): it is published on its
own as the ``lightrag-cli`` distribution and must run without the server stack.
"""

from lightrag_cli._version import __version__
from lightrag_cli.client import (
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
    "__version__",
]
