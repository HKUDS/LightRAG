"""Thin async REST client for ``lightrag-server``.

Targets one server instance (and therefore one workspace, per
``docs/design/ServerInstanceContract.md``) via ``base_url`` and authenticates
with ``X-API-Key``. Keeps runtime imports restricted to the standard library
and ``aiohttp``: this package must never import ``lightrag``, so it runs where
only the ``lightrag-cli`` distribution is installed.
"""

from __future__ import annotations

import asyncio
import math
import mimetypes
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Sequence
from urllib.parse import quote, urlparse

import aiohttp

from lightrag_cli._version import __version__

DEFAULT_SERVER_URL = "http://127.0.0.1:9621"
DEFAULT_TIMEOUT_SECONDS = 120.0
_ERROR_BODY_PREVIEW_CHARS = 500

QUERY_MODES: tuple[str, ...] = (
    "local",
    "global",
    "hybrid",
    "naive",
    "mix",
    "bypass",
)
RETRIEVE_MODES: tuple[str, ...] = ("local", "global", "hybrid", "naive", "mix")
# Mirrors QueryRequest.doc_ids. The server checks the limit before deduplication.
MAX_QUERY_DOC_IDS = 1000
# Mirrors DocStatus in lightrag/base.py, excluding deprecated "preprocessed".
DOC_STATUSES: tuple[str, ...] = (
    "pending",
    "parsing",
    "analyzing",
    "processing",
    "processed",
    "failed",
    "deleting",
)
SORT_FIELDS: tuple[str, ...] = ("created_at", "updated_at", "id", "file_path")
SORT_DIRECTIONS: tuple[str, ...] = ("asc", "desc")


class LightRAGConfigError(ValueError):
    """Raised when client configuration is invalid."""


class LightRAGValidationError(ValueError):
    """Raised when an API call receives invalid arguments."""


class LightRAGConnectionError(RuntimeError):
    """Raised when ``lightrag-server`` cannot be reached or times out."""


class LightRAGAPIError(RuntimeError):
    """Raised when ``lightrag-server`` returns an error status or invalid JSON."""

    def __init__(self, status: int, detail: str, path: str) -> None:
        self.status = status
        self.detail = detail
        self.path = path
        super().__init__(f"LightRAG API {path} returned HTTP {status}: {detail}")


# ``_request``'s default: the configured per-request timeout.
_CONFIG_TIMEOUT = object()


def _validate_base_url(url: str) -> str:
    if not isinstance(url, str) or not url.strip():
        raise LightRAGConfigError("base_url must be a non-empty http(s) URL")
    cleaned = url.strip()
    if any(ch.isspace() for ch in cleaned):
        raise LightRAGConfigError("base_url must not contain whitespace")
    try:
        parsed = urlparse(cleaned)
        parsed.port  # noqa: B018 -- raises ValueError on a malformed port
    except ValueError as exc:
        raise LightRAGConfigError(f"base_url is not a valid URL: {exc}") from exc
    if parsed.scheme not in ("http", "https"):
        raise LightRAGConfigError(
            f"base_url must use http or https scheme, got {parsed.scheme!r}"
        )
    if not parsed.hostname:
        raise LightRAGConfigError("base_url must include a host")
    if parsed.username is not None or parsed.password is not None:
        raise LightRAGConfigError(
            "base_url must not embed credentials; pass api_key instead"
        )
    # urlparse does not distinguish empty components from absent ones.
    if "?" in cleaned or "#" in cleaned:
        raise LightRAGConfigError(
            "base_url must not include a query string or fragment"
        )
    return cleaned.rstrip("/")


def _is_valid_timeout(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0
    )


@dataclass(frozen=True)
class LightRAGClientConfig:
    """Validated connection settings for a single ``lightrag-server`` instance."""

    base_url: str = DEFAULT_SERVER_URL
    api_key: str | None = field(default=None, repr=False)
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    def __post_init__(self) -> None:
        object.__setattr__(self, "base_url", _validate_base_url(self.base_url))

        if self.api_key is not None:
            if not isinstance(self.api_key, str):
                raise LightRAGConfigError("api_key must be a string")
            object.__setattr__(self, "api_key", self.api_key.strip() or None)

        if not _is_valid_timeout(self.timeout_seconds):
            raise LightRAGConfigError(
                "timeout_seconds must be a finite positive number"
            )
        object.__setattr__(self, "timeout_seconds", float(self.timeout_seconds))


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LightRAGValidationError(f"'{name}' must be a non-empty string")
    return value.strip()


def _optional_non_empty_str(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise LightRAGValidationError(
            f"'{name}' must be a non-empty string when provided"
        )
    return value


def _validate_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise LightRAGValidationError(f"'{name}' must be an integer")
    return value


def _optional_int(value: Any, name: str) -> int | None:
    if value is None:
        return None
    return _validate_int(value, name)


def validate_upload_path(file_path: str | Path) -> Path:
    """Validate that ``file_path`` points to an existing regular file."""
    path = Path(file_path)
    try:
        # Before Python 3.13 these raise PermissionError (e.g. under an
        # unreadable directory) instead of returning False.
        exists = path.exists()
        is_file = exists and path.is_file()
    except OSError as exc:
        raise LightRAGValidationError(f"Cannot access {path}: {exc}") from exc
    if not exists:
        raise LightRAGValidationError(f"File not found: {path}")
    if not is_file:
        raise LightRAGValidationError(f"Path is not a regular file: {path}")
    return path


def open_upload_file(path: Path) -> BinaryIO:
    """Open a validated path for upload, reporting open failures as input errors."""
    try:
        return path.open("rb")
    except OSError as exc:
        raise LightRAGValidationError(f"Cannot open file {path}: {exc}") from exc


def _validate_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise LightRAGValidationError(f"'{name}' must be a boolean")
    return value


def _optional_bool(value: Any, name: str) -> bool | None:
    if value is None:
        return None
    return _validate_bool(value, name)


def _validate_enum(value: Any, name: str, choices: tuple[str, ...]) -> str:
    if not isinstance(value, str) or value not in choices:
        raise LightRAGValidationError(f"'{name}' must be one of: {', '.join(choices)}")
    return value


def _optional_str_list(
    value: Sequence[str] | None,
    name: str,
    *,
    choices: tuple[str, ...] | None = None,
    strip: bool = True,
) -> list[str] | None:
    """Validate a list of non-blank strings.

    Pass ``strip=False`` to send the entries as given, so the client sends
    what a direct REST call would: query keywords, which the server trims
    itself, and document IDs, which the server matches exactly.
    """
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise LightRAGValidationError(f"'{name}' must be a list of strings")
    items: list[str] = []
    for entry in value:
        if not isinstance(entry, str) or not entry.strip():
            raise LightRAGValidationError(f"'{name}' entries must be non-empty strings")
        cleaned = entry.strip() if strip else entry
        if choices is not None and cleaned not in choices:
            raise LightRAGValidationError(
                f"'{name}' entries must be in: {', '.join(choices)}"
            )
        items.append(cleaned)
    return items


def _add_doc_filter(payload: dict[str, Any], doc_ids: Sequence[str] | None) -> None:
    """Keep an explicit selection distinct from an unrestricted search."""
    if doc_ids is None:
        return
    if payload["mode"] != "naive":
        raise LightRAGValidationError("'doc_ids' requires mode='naive'")
    # Custom IDs are stored verbatim. Stripping one can select a different document.
    ids = _optional_str_list(doc_ids, "doc_ids", strip=False)
    if not ids or len(ids) > MAX_QUERY_DOC_IDS:
        raise LightRAGValidationError(
            f"'doc_ids' must contain between 1 and {MAX_QUERY_DOC_IDS} document IDs"
        )
    payload["doc_ids"] = ids


def _extract_error_detail(payload: Any, fallback_text: str) -> str:
    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        if isinstance(detail, str) and detail.strip():
            return detail.strip()
        if isinstance(detail, list):
            parts: list[str] = []
            for item in detail:
                if isinstance(item, dict):
                    loc = ".".join(str(x) for x in item.get("loc", ()))
                    msg = str(item.get("msg", "")).strip()
                    parts.append(f"{loc}: {msg}" if loc and msg else (msg or str(item)))
                else:
                    parts.append(str(item))
            joined = "; ".join(p for p in parts if p)
            if joined:
                return joined[:_ERROR_BODY_PREVIEW_CHARS]
        if detail is not None:
            return str(detail)[:_ERROR_BODY_PREVIEW_CHARS]
    text = fallback_text.strip()
    return text[:_ERROR_BODY_PREVIEW_CHARS] if text else "no error detail provided"


class LightRAGClient:
    """Async REST client wrapping ``lightrag-server`` public endpoints.

    Every endpoint expects a JSON response. An empty body raises
    ``LightRAGAPIError`` even on a successful HTTP status.

    An HTTP error response raises ``LightRAGAPIError`` with the server's
    detail, also on an injected session created with
    ``raise_for_status=True``: the client turns that check off for its own
    requests, without changing the session. A ``raise_for_status`` callback
    still runs; an exception it raises surfaces as
    ``LightRAGConnectionError``, not ``LightRAGAPIError``.
    """

    def __init__(
        self,
        config: LightRAGClientConfig,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> None:
        self.config = config
        self._session = session
        self._owns_session = session is None

    async def __aenter__(self) -> LightRAGClient:
        self._ensure_session()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    def _ensure_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=self.config.timeout_seconds)
            self._session = aiohttp.ClientSession(timeout=timeout)
            self._owns_session = True
        return self._session

    async def close(self) -> None:
        """Close the HTTP session if this client created it."""
        if (
            self._owns_session
            and self._session is not None
            and not self._session.closed
        ):
            await self._session.close()

    def _headers(self) -> dict[str, str]:
        headers: dict[str, str] = {
            "Accept": "application/json",
            "User-Agent": f"lightrag-cli/{__version__}",
        }
        if self.config.api_key:
            headers["X-API-Key"] = self.config.api_key
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        data: Any | None = None,
        timeout_seconds: float | None | object = _CONFIG_TIMEOUT,
    ) -> Any:
        """Send one request; ``timeout_seconds=None`` means no time limit."""
        url = f"{self.config.base_url}{path}"
        session = self._ensure_session()
        uses_builtin_status_check = getattr(session, "raise_for_status", None) is True
        limit = (
            self.config.timeout_seconds
            if timeout_seconds is _CONFIG_TIMEOUT
            else timeout_seconds
        )
        try:
            async with session.request(
                method,
                url,
                headers=self._headers(),
                params=params,
                json=json_body,
                data=data,
                timeout=aiohttp.ClientTimeout(total=limit),
                raise_for_status=False if uses_builtin_status_check else None,
            ) as resp:
                # The diagnostic preview can contain undecodable bytes. JSON
                # below is still decoded strictly from the original body.
                raw_text = await resp.text(errors="replace")
                try:
                    parsed_json = await resp.json(content_type=None)
                except Exception:
                    parsed_json = None

                if resp.status >= 400:
                    raise LightRAGAPIError(
                        resp.status, _extract_error_detail(parsed_json, raw_text), path
                    )
                if parsed_json is None:
                    preview = raw_text.strip()[:200] or "<empty>"
                    raise LightRAGAPIError(
                        resp.status,
                        f"expected JSON response body, got: {preview}",
                        path,
                    )
                return parsed_json
        except LightRAGAPIError:
            raise
        except asyncio.TimeoutError as exc:
            after = f" after {limit:g}s" if limit is not None else ""
            message = f"LightRAG request {method} {path} timed out{after}"
            if method != "GET":
                # The server does not stop when the client gives up.
                message += (
                    "; the request may have reached the server, which may still"
                    " be carrying it out: its outcome is unknown"
                )
            raise LightRAGConnectionError(message) from exc
        except aiohttp.ClientError as exc:
            raise LightRAGConnectionError(
                f"Failed to reach LightRAG server at {self.config.base_url} "
                f"({method} {path}): {exc}"
            ) from exc

    async def delete_documents(
        self,
        doc_ids: Sequence[str],
        *,
        delete_file: bool = False,
        delete_llm_cache: bool = False,
    ) -> dict[str, Any]:
        """Start deleting documents via ``DELETE /documents/delete_document``.

        The server answers HTTP 200 whether it starts the deletion or refuses
        it: read ``status`` (``deletion_started``, ``busy``, ``not_allowed``).
        ``deletion_started`` means a background job began, not that it
        finished. Non-boolean deletion flags raise ``LightRAGValidationError``
        before the request.
        """
        if isinstance(doc_ids, str) or not doc_ids:
            raise LightRAGValidationError("doc_ids must be a non-empty list")
        body = {
            "doc_ids": _optional_str_list(doc_ids, "doc_id", strip=False),
            "delete_file": _validate_bool(delete_file, "delete_file"),
            "delete_llm_cache": _validate_bool(delete_llm_cache, "delete_llm_cache"),
        }
        return await self._request(
            "DELETE", "/documents/delete_document", json_body=body
        )

    async def clear_documents(
        self,
        *,
        delete_parsed_files: bool = False,
        clear_llm_cache: bool = False,
        timeout_seconds: float | None = None,
    ) -> dict[str, Any]:
        """Delete every document of the workspace via ``DELETE /documents``.

        Pass booleans for the parsed-file and cache deletion flags.
        Invalid flags raise ``LightRAGValidationError`` before the request.
        Synchronous on the server and possibly long, so it has no time limit
        unless ``timeout_seconds`` sets a finite positive limit. The server
        answers HTTP 200 with ``status`` ``success``, ``partial_success``, ``busy``
        or ``fail``.
        """
        if timeout_seconds is not None and not _is_valid_timeout(timeout_seconds):
            raise LightRAGValidationError(
                "'timeout_seconds' must be a finite positive number when provided"
            )
        params = {
            key: "true"
            for key, enabled in (
                ("delete_parsed_files", delete_parsed_files),
                ("clear_llm_cache", clear_llm_cache),
            )
            if _validate_bool(enabled, key)
        }
        return await self._request(
            "DELETE",
            "/documents",
            params=params or None,
            timeout_seconds=timeout_seconds,
        )

    async def health(self) -> dict[str, Any]:
        return await self._request("GET", "/health")

    async def get_status_counts(self) -> dict[str, Any]:
        return await self._request("GET", "/documents/status_counts")

    async def get_pipeline_status(self) -> dict[str, Any]:
        return await self._request("GET", "/documents/pipeline_status")

    async def get_supported_file_types(self) -> dict[str, Any]:
        return await self._request("GET", "/documents/supported_file_types")

    async def status(self) -> dict[str, Any]:
        """Fetch ``/health``, status counts and pipeline status together, unchanged.

        ``lightrag_cli.views.status_view`` turns the result into a summary.
        """
        requests = [
            asyncio.create_task(self.health()),
            asyncio.create_task(self.get_status_counts()),
            asyncio.create_task(self.get_pipeline_status()),
        ]
        try:
            health, counts, pipeline = await asyncio.gather(*requests)
        except BaseException:
            # gather propagates the first failure while its siblings still hold
            # connections. Drain them before returning the original error.
            for task in requests:
                task.cancel()
            await asyncio.gather(*requests, return_exceptions=True)
            raise
        return {"health": health, "status_counts": counts, "pipeline": pipeline}

    async def query(
        self,
        query: str,
        *,
        mode: str = "mix",
        doc_ids: Sequence[str] | None = None,
        top_k: int | None = None,
        chunk_top_k: int | None = None,
        response_type: str | None = None,
        hl_keywords: Sequence[str] | None = None,
        ll_keywords: Sequence[str] | None = None,
        user_prompt: str | None = None,
        enable_rerank: bool | None = None,
        include_references: bool | None = None,
        include_chunk_content: bool | None = None,
        max_total_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": _require_non_empty_str(query, "query"),
            "mode": _validate_enum(mode, "mode", QUERY_MODES),
        }
        _add_doc_filter(payload, doc_ids)
        for key, raw in (
            ("top_k", top_k),
            ("chunk_top_k", chunk_top_k),
            ("max_total_tokens", max_total_tokens),
        ):
            if (val := _optional_int(raw, key)) is not None:
                payload[key] = val
        # Sent verbatim: the server keeps these strings as given and uses them
        # in the answer cache key, so stripping here would make a client call
        # miss the entries of the same REST request.
        for key, raw in (
            ("response_type", response_type),
            ("user_prompt", user_prompt),
        ):
            if (val := _optional_non_empty_str(raw, key)) is not None:
                payload[key] = val
        for key, raw in (("hl_keywords", hl_keywords), ("ll_keywords", ll_keywords)):
            if (val := _optional_str_list(raw, key, strip=False)) is not None:
                payload[key] = val
        for key, raw in (
            ("enable_rerank", enable_rerank),
            ("include_references", include_references),
            ("include_chunk_content", include_chunk_content),
        ):
            if (val := _optional_bool(raw, key)) is not None:
                payload[key] = val
        return await self._request("POST", "/query", json_body=payload)

    async def retrieve(
        self,
        query: str,
        *,
        mode: str = "mix",
        doc_ids: Sequence[str] | None = None,
        top_k: int | None = None,
        chunk_top_k: int | None = None,
        hl_keywords: Sequence[str] | None = None,
        ll_keywords: Sequence[str] | None = None,
        enable_rerank: bool | None = None,
        max_entity_tokens: int | None = None,
        max_relation_tokens: int | None = None,
        max_total_tokens: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "query": _require_non_empty_str(query, "query"),
            "mode": _validate_enum(mode, "mode", RETRIEVE_MODES),
        }
        _add_doc_filter(payload, doc_ids)
        for key, raw in (
            ("top_k", top_k),
            ("chunk_top_k", chunk_top_k),
            ("max_entity_tokens", max_entity_tokens),
            ("max_relation_tokens", max_relation_tokens),
            ("max_total_tokens", max_total_tokens),
        ):
            if (val := _optional_int(raw, key)) is not None:
                payload[key] = val
        for key, raw in (("hl_keywords", hl_keywords), ("ll_keywords", ll_keywords)):
            if (val := _optional_str_list(raw, key, strip=False)) is not None:
                payload[key] = val
        if (rerank := _optional_bool(enable_rerank, "enable_rerank")) is not None:
            payload["enable_rerank"] = rerank
        return await self._request("POST", "/query/data", json_body=payload)

    async def search_graph_labels(self, query: str, *, limit: int = 20) -> list[str]:
        cleaned = _require_non_empty_str(query, "query")
        validated_limit = _validate_int(limit, "limit")
        return await self._request(
            "GET",
            "/graph/label/search",
            params={"q": cleaned, "limit": validated_limit},
        )

    async def get_knowledge_graph(
        self, label: str, *, max_depth: int = 2, max_nodes: int = 100
    ) -> dict[str, Any]:
        cleaned = _require_non_empty_str(label, "label")
        depth = _validate_int(max_depth, "max_depth")
        nodes = _validate_int(max_nodes, "max_nodes")
        return await self._request(
            "GET",
            "/graphs",
            params={"label": cleaned, "max_depth": depth, "max_nodes": nodes},
        )

    async def list_documents(
        self,
        *,
        page: int = 1,
        page_size: int = 20,
        status_filters: Sequence[str] | None = None,
        sort_field: str = "updated_at",
        sort_direction: str = "desc",
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "page": _validate_int(page, "page"),
            "page_size": _validate_int(page_size, "page_size"),
            "sort_field": _validate_enum(sort_field, "sort_field", SORT_FIELDS),
            "sort_direction": _validate_enum(
                sort_direction, "sort_direction", SORT_DIRECTIONS
            ),
        }
        statuses = _optional_str_list(
            status_filters, "status_filters", choices=DOC_STATUSES
        )
        if statuses is not None:
            payload["status_filters"] = statuses
        return await self._request("POST", "/documents/paginated", json_body=payload)

    async def get_track_status(self, track_id: str) -> dict[str, Any]:
        cleaned = _require_non_empty_str(track_id, "track_id")
        encoded = quote(cleaned, safe="")
        return await self._request("GET", f"/documents/track_status/{encoded}")

    async def insert_text(self, text: str, *, file_source: str) -> dict[str, Any]:
        """Queue ``text`` via ``POST /documents/text``.

        ``file_source`` is required: the server rejects text without one (its
        request model marks the field optional, but the handler does not).
        """
        body: dict[str, Any] = {
            "text": _require_non_empty_str(text, "text"),
            "file_source": _require_non_empty_str(file_source, "file_source"),
        }
        return await self._request("POST", "/documents/text", json_body=body)

    async def upload_file(self, file_path: str | Path) -> dict[str, Any]:
        """Upload a local file via multipart ``POST /documents/upload``."""
        path = validate_upload_path(file_path)

        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        with open_upload_file(path) as fh:
            # quote_fields=False sends the basename as is: the server does not
            # percent-decode it, so quoting would break non-ASCII names and the
            # parser hints carried in the filename.
            form = aiohttp.FormData(quote_fields=False)
            form.add_field(
                "file",
                fh,
                filename=path.name,
                content_type=content_type,
            )
            return await self._request("POST", "/documents/upload", data=form)
