#!/usr/bin/env python3
"""Opt-in LightRAG bridge for the local Claude-Mem persistent memory worker.

Connects LightRAG query and ingestion workflows to ``thedotmack/claude-mem``
over its verified ``http://127.0.0.1:37777`` worker API using the 3-step
progressive-disclosure recall flow (``search`` / ``semantic`` -> ``timeline`` ->
``observations/batch``) plus explicit opt-in ``memory/save``.

Rules a caller must know:

- Project isolation fails closed: every read and write requires a non-empty
  ``project`` (or LightRAG ``workspace``), and read paths defensively filter
  returned records by ``project``.
- Automated batch reads always pass ``countAccess: false``.
- Semantic fallback (``POST /api/context/semantic``) only runs when
  ``len(query.strip()) >= 3``.
- Timeline lookups (``GET /api/timeline``) enforce mutual exclusivity between
  ``anchor`` and ``query``.
- Writes (``POST /api/memory/save``) are strictly opt-in and redact nested
  ``<private>...</private>`` blocks, case-insensitive ``Bearer`` tokens, and
  common API key patterns across ``text``, ``title``, and ``metadata`` first.
- Worker unavailability degrades gracefully on reads and queries without
  crashing the host LightRAG pipeline.
"""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field, replace
import ipaddress
import json
import os
import re
import sys
from typing import Any, Sequence
import urllib.error
import urllib.parse
import urllib.request

from lightrag.base import QueryParam
from lightrag.tools._json_stdout import print_json
from lightrag.utils import logger

DEFAULT_CLAUDE_MEM_URL = "http://127.0.0.1:37777"
DEFAULT_USER_AGENT = "claude-mem-lightrag/0.1.0"
DEFAULT_TIMEOUT_SECONDS = 5.0
PINNED_MCP_PACKAGE = "claude-mem@17.18.1"
HOSTED_MCP_URL = "https://cmem.ai/api/mcp"
HOSTED_OAUTH_REGISTER_URL = "https://cmem.ai/oauth/register"

_ALLOWED_SCHEMES = frozenset({"http", "https"})
_MAX_RESPONSE_BYTES = 1 * 1024 * 1024  # 1 MiB safety cap
_MAX_PRIVATE_PASSES = 8
_CONTROL_CHAR_RE = re.compile(r"[\r\n\x00]")
_PRIVATE_KEY_BLOCK_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
    re.IGNORECASE,
)

_AUTH_BEARER_RE = re.compile(
    r"(Authorization\s*:\s*Bearer\s+)\S+",
    re.IGNORECASE,
)

_STANDALONE_BEARER_RE = re.compile(
    r"(?<![A-Za-z0-9])Bearer\s+(?=[A-Za-z0-9._~+/=-]*[0-9._~+/=-]|[A-Za-z0-9._~+/=-]{6,})"
    r"[A-Za-z0-9._~+/=-]{3,}",
    re.IGNORECASE,
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{8,}"),
    re.compile(r"(?<![A-Za-z0-9])gh[pousr]_[A-Za-z0-9_]{8,}"),
    re.compile(r"(?<![A-Za-z0-9])github_pat_[A-Za-z0-9_]{10,}"),
    re.compile(r"(?<![A-Za-z0-9])AIza[0-9A-Za-z_-]{12,}"),
    re.compile(r"(?<![A-Za-z0-9])AKIA[0-9A-Z]{12,}"),
    re.compile(r"(?<![A-Za-z0-9])xox[bpas]-[0-9A-Za-z-]{8,}"),
)

_USER_PROMPT_HEADING_RE = re.compile(r"\bUser Prompt\s+#\d+\b", re.IGNORECASE)
_OBS_ID_RE = re.compile(r"(?<![A-Za-z0-9_])#(\d+)\b")


def _is_loopback_host(hostname: str | None) -> bool:
    """Return True if ``hostname`` resolves syntactically to loopback."""
    if not hostname:
        return False
    host = hostname.strip().lower().strip("[]")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if ip.is_loopback:
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        return ip.ipv4_mapped.is_loopback
    return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block all HTTP 3xx redirects to prevent credential or host leakage."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(
            newurl, code, f"Redirects disabled ({code})", headers, fp
        )


def validate_project(project: str | None) -> str:
    """Validate and normalize a non-empty project name (fail closed)."""
    if not isinstance(project, str) or _CONTROL_CHAR_RE.search(project):
        raise ValueError("project must be a valid single-line non-empty string")
    cleaned = project.strip()
    if not cleaned:
        raise ValueError("project must be a non-empty string")
    return cleaned


def validate_base_url(base_url: str, *, allow_remote: bool = False) -> str:
    """Validate worker URL, defaulting to loopback-only unless remote HTTPS opted in."""
    if not isinstance(base_url, str) or _CONTROL_CHAR_RE.search(base_url):
        raise ValueError("base_url must be a clean single-line http(s) URL")
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must be a non-empty http(s) URL")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Unsupported Claude-Mem base_url: {base_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not contain embedded user:pass credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain query parameters or fragments")
    if not _is_loopback_host(parsed.hostname):
        if not allow_remote:
            raise ValueError(
                "Remote Claude-Mem base_url requires allow_remote=True and https://"
            )
        if scheme != "https":
            raise ValueError("Remote Claude-Mem base_url must use https://")
    return cleaned


def _find_tag_end_quote_aware(text: str, start: int) -> int | None:
    """Scan from after tag name to closing ``>``, respecting single/double quotes."""
    quote: str | None = None
    idx = start
    length = len(text)
    while idx < length:
        ch = text[idx]
        if quote is not None:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ">":
            return idx + 1
        idx += 1
    return None


def _strip_private_single_pass(text: str) -> str:
    """Linear-time single pass stripping nested/unclosed ``<private>`` blocks."""
    out: list[str] = []
    lower = text.lower()
    n = len(text)
    pos = 0
    depth = 0
    outer_start = -1

    while pos < n:
        lt = text.find("<", pos)
        if lt == -1:
            if depth == 0:
                out.append(text[pos:])
            return "".join(out)

        if depth == 0:
            out.append(text[pos:lt])

        if lower.startswith("<private", lt):
            after = lt + 8
            if after == n or text[after] in (">", "/", " ", "\t", "\r", "\n", "\f"):
                tag_end = _find_tag_end_quote_aware(text, after)
                if tag_end is None:
                    # Unclosed <private ... attribute or tag -> fail closed to EOF
                    return "".join(out)
                if depth == 0:
                    outer_start = lt
                depth += 1
                pos = tag_end
                continue

        if lower.startswith("</private", lt):
            after = lt + 9
            if after == n or text[after] in (">", " ", "\t", "\r", "\n", "\f"):
                tag_end = _find_tag_end_quote_aware(text, after)
                if tag_end is None:
                    return "".join(out)
                if depth > 0:
                    depth -= 1
                    if depth == 0:
                        outer_start = -1
                pos = tag_end
                continue

        if depth == 0:
            out.append("<")
        pos = lt + 1

    if depth > 0 and outer_start >= 0:
        return "".join(out)
    return "".join(out)


def strip_private_tags(text: str) -> str:
    """Strip nested, reconstructed, and unclosed ``<private>`` blocks in linear time."""
    current = text
    for _ in range(_MAX_PRIVATE_PASSES):
        updated = _strip_private_single_pass(current)
        if updated == current:
            return updated
        current = updated
    # Fail closed if adversarial reconstruction exceeds bounded passes
    idx = current.lower().find("<private")
    return current[:idx] if idx >= 0 else ""


def redact_secrets(text: str) -> str:
    """Strip private tags and redact Bearer tokens and API keys from text."""
    cleaned = strip_private_tags(text)
    cleaned = _PRIVATE_KEY_BLOCK_RE.sub("[REDACTED_PRIVATE_KEY]", cleaned)
    cleaned = _AUTH_BEARER_RE.sub(r"\1[REDACTED]", cleaned)
    cleaned = _STANDALONE_BEARER_RE.sub("Bearer [REDACTED]", cleaned)
    for pattern in _SECRET_PATTERNS:
        cleaned = pattern.sub("[REDACTED_API_KEY]", cleaned)
    return cleaned


def redact_payload_value(value: Any) -> Any:
    """Recursively apply :func:`redact_secrets` across strings and containers."""
    if isinstance(value, str):
        return redact_secrets(value)
    if isinstance(value, dict):
        return {
            (redact_secrets(k) if isinstance(k, str) else k): redact_payload_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact_payload_value(item) for item in value]
    if isinstance(value, tuple):
        return [redact_payload_value(item) for item in value]
    return value


def parse_observation_ids(text: str) -> list[int]:
    """Extract unique positive ``#<id>`` observation IDs in order, ignoring User Prompt headers."""
    if not isinstance(text, str) or not text:
        return []
    cleaned = _USER_PROMPT_HEADING_RE.sub(" ", text)
    seen: set[int] = set()
    ids: list[int] = []
    for match in _OBS_ID_RE.finditer(cleaned):
        obs_id = int(match.group(1))
        if obs_id > 0 and obs_id not in seen:
            seen.add(obs_id)
            ids.append(obs_id)
    return ids


def claude_mem_mcp_config() -> dict[str, Any]:
    """Return pinned Claude-Mem MCP client transport descriptors."""
    return {
        "local_stdio": {
            "command": "npx",
            "args": ["-y", PINNED_MCP_PACKAGE, "mcp"],
            "requires_api_key": False,
        },
        "hosted_http": {
            "url": HOSTED_MCP_URL,
            "oauth_register_url": HOSTED_OAUTH_REGISTER_URL,
            "auth": "oauth2_pkce_dcr",
            "requires_api_key": False,
        },
    }


def format_observations_context(observations: Sequence[dict[str, Any]]) -> str:
    """Format full observation records into compact prompt-ready context."""
    lines: list[str] = []
    for obs in observations:
        if not isinstance(obs, dict):
            continue
        obs_id = obs.get("id")
        title = str(obs.get("title") or "").strip()
        obs_type = str(obs.get("type") or "observation").strip()
        body = str(
            obs.get("narrative")
            or obs.get("text")
            or obs.get("content")
            or obs.get("subtitle")
            or ""
        ).strip()
        header = f"#{obs_id}" if obs_id is not None else "obs"
        if title:
            header = f"{header} [{obs_type}] {title}"
        else:
            header = f"{header} [{obs_type}]"
        if body:
            lines.append(f"- {header}: {body}")
        else:
            lines.append(f"- {header}")
    return "\n".join(lines)


def _filter_by_project(items: Any, project: str) -> list[dict[str, Any]]:
    """Fail-closed: keep only dict entries whose ``project`` is a string matching ``project``."""
    if not isinstance(items, list):
        return []
    filtered: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        item_project = item.get("project")
        if not isinstance(item_project, str) or item_project.strip() != project:
            continue
        filtered.append(item)
    return filtered


def _extract_observation_ids(items: Sequence[dict[str, Any]]) -> list[int]:
    seen: set[int] = set()
    ids: list[int] = []
    for item in items:
        raw_id = item.get("id")
        if isinstance(raw_id, bool):
            continue
        if isinstance(raw_id, int) and raw_id > 0 and raw_id not in seen:
            seen.add(raw_id)
            ids.append(raw_id)
        elif isinstance(raw_id, str) and raw_id.isdigit():
            val = int(raw_id)
            if val > 0 and val not in seen:
                seen.add(val)
                ids.append(val)
    return ids


@dataclass(frozen=True)
class ClaudeMemRecallResult:
    """Structured result from the 3-step Claude-Mem progressive disclosure flow."""

    project: str
    query: str
    available: bool
    observations: list[dict[str, Any]] = field(default_factory=list)
    search_ids: list[int] = field(default_factory=list)
    semantic_ids: list[int] = field(default_factory=list)
    timeline_ids: list[int] = field(default_factory=list)
    timeline_text: str = ""
    context_text: str = ""


class ClaudeMemClient:
    """HTTP client for the local ``thedotmack/claude-mem`` worker API."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        token: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        user_agent: str = DEFAULT_USER_AGENT,
        allow_remote: bool = False,
        allow_save: bool = False,
    ) -> None:
        self._allow_remote = bool(allow_remote)
        self._allow_save = bool(allow_save)
        raw_url = (
            base_url
            if base_url is not None
            else os.environ.get("CLAUDE_MEM_URL", DEFAULT_CLAUDE_MEM_URL)
        )
        self.base_url = validate_base_url(raw_url, allow_remote=self._allow_remote)
        raw_token = token if token is not None else os.environ.get("CLAUDE_MEM_TOKEN")
        if isinstance(raw_token, str):
            if _CONTROL_CHAR_RE.search(raw_token):
                raise ValueError("token must not contain control characters")
            self._token: str | None = raw_token.strip() or None
        else:
            self._token = None
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = float(timeout)
        if not isinstance(user_agent, str) or _CONTROL_CHAR_RE.search(user_agent) or not user_agent.strip():
            raise ValueError("user_agent must be a clean single-line non-empty string")
        self.user_agent = user_agent.strip()
        self._opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _NoRedirectHandler(),
        )

    def _build_headers(
        self, *, include_auth: bool = True, has_body: bool = False
    ) -> dict[str, str]:
        headers = {
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }
        if has_body:
            headers["Content-Type"] = "application/json"
        if include_auth and self._token is not None:
            headers["X-Claude-Mem-Token"] = self._token
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
        include_auth: bool = True,
    ) -> tuple[bool, Any, str | None]:
        base_url = validate_base_url(self.base_url, allow_remote=self._allow_remote)
        url = f"{base_url}{path}"
        if params:
            encoded = urllib.parse.urlencode(
                [(k, v) for k, v in params.items() if v is not None]
            )
            if encoded:
                url = f"{url}?{encoded}"

        data: bytes | None = None
        has_body = body is not None
        if has_body:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")

        req = urllib.request.Request(
            url,
            data=data,
            headers=self._build_headers(include_auth=include_auth, has_body=has_body),
            method=method,
        )
        try:
            with self._opener.open(req, timeout=self.timeout) as resp:
                status = getattr(resp, "status", 200)
                raw_cl = resp.headers.get("Content-Length") if getattr(resp, "headers", None) else None
                expected_length: int | None = None
                if isinstance(raw_cl, str) and raw_cl.strip().isdigit():
                    expected_length = int(raw_cl.strip())
                    if expected_length > _MAX_RESPONSE_BYTES:
                        logger.warning(f"Claude-Mem response exceeds limit ({expected_length} bytes) on {method} {path}")
                        return False, None, "response_too_large"
                raw_bytes = resp.read(_MAX_RESPONSE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            logger.warning(f"Claude-Mem HTTP {exc.code} on {method} {path}")
            return False, None, f"http_{exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning(f"Claude-Mem offline on {method} {path}: {exc}")
            return False, None, str(exc)

        if len(raw_bytes) > _MAX_RESPONSE_BYTES:
            logger.warning(f"Claude-Mem response exceeded {_MAX_RESPONSE_BYTES} bytes on {method} {path}")
            return False, None, "response_too_large"
        if expected_length is not None and len(raw_bytes) < expected_length:
            logger.warning(f"Claude-Mem truncated response ({len(raw_bytes)}/{expected_length}) on {method} {path}")
            return False, None, "truncated_response"

        if not (200 <= status < 300):
            logger.warning(f"Claude-Mem unexpected status {status} on {method} {path}")
            return False, None, f"http_{status}"

        try:
            raw = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            logger.warning(f"Claude-Mem invalid UTF-8 on {method} {path}: {exc}")
            return False, None, "invalid_utf8"

        if not raw.strip():
            return True, {}, None
        try:
            return True, json.loads(raw), None
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            logger.warning(f"Claude-Mem invalid JSON on {method} {path}: {exc}")
            return False, None, "invalid_json"

    def health(self) -> dict[str, Any]:
        """Probe ``GET /api/health`` and degrade gracefully when offline."""
        ok, payload, err = self._request_json("GET", "/api/health", include_auth=False)
        if not ok:
            return {"ok": False, "status": "offline", "error": err or "unreachable"}
        if isinstance(payload, dict):
            return {"ok": True, **payload}
        return {"ok": True, "payload": payload}

    def search(
        self,
        query: str,
        *,
        project: str,
        obs_type: str | None = None,
        result_type: str | None = None,
        limit: int = 10,
        offset: int = 0,
    ) -> dict[str, Any]:
        """Step 1 index discovery via ``GET /api/search?format=json``."""
        proj = validate_project(project)
        params: dict[str, Any] = {
            "query": query,
            "project": proj,
            "limit": max(1, int(limit)),
            "format": "json",
        }
        if offset > 0:
            params["offset"] = int(offset)
        if obs_type is not None and obs_type.strip():
            params["obs_type"] = obs_type.strip()
        if result_type is not None and result_type.strip():
            params["type"] = result_type.strip()

        ok, payload, err = self._request_json("GET", "/api/search", params=params)
        if not ok or payload is None:
            return {
                "available": False,
                "error": err,
                "observations": [],
                "sessions": [],
                "prompts": [],
                "totalResults": 0,
                "query": query,
            }

        if isinstance(payload, list):
            observations = _filter_by_project(payload, proj)
            sessions: list[dict[str, Any]] = []
            prompts: list[dict[str, Any]] = []
            resp_query = query
        elif isinstance(payload, dict):
            observations = _filter_by_project(payload.get("observations"), proj)
            sessions = _filter_by_project(payload.get("sessions"), proj)
            prompts = _filter_by_project(payload.get("prompts"), proj)
            resp_query = payload.get("query", query)
        else:
            observations, sessions, prompts, resp_query = [], [], [], query
        return {
            "available": True,
            "observations": observations,
            "sessions": sessions,
            "prompts": prompts,
            "totalResults": len(observations) + len(sessions) + len(prompts),
            "query": resp_query,
        }

    def semantic_context(
        self,
        query: str,
        *,
        project: str,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Step 1b semantic index fallback via ``POST /api/context/semantic``."""
        proj = validate_project(project)
        trimmed = query.strip() if isinstance(query, str) else ""
        if len(trimmed) < 3:
            return {
                "available": True,
                "skipped": True,
                "context": "",
                "count": 0,
                "ids": [],
            }

        ok, payload, err = self._request_json(
            "POST",
            "/api/context/semantic",
            body={
                "q": trimmed,
                "project": proj,
                "limit": max(1, int(limit)),
                "format": "index",
            },
        )
        if not ok or not isinstance(payload, dict):
            return {
                "available": False,
                "skipped": False,
                "error": err,
                "context": "",
                "count": 0,
                "ids": [],
            }
        context = str(payload.get("context") or "")
        ids = parse_observation_ids(context)
        return {
            "available": True,
            "skipped": False,
            "context": context,
            "count": int(payload.get("count") or len(ids)),
            "ids": ids,
        }

    def timeline(
        self,
        *,
        project: str,
        anchor: int | None = None,
        query: str | None = None,
        depth_before: int = 2,
        depth_after: int = 2,
    ) -> dict[str, Any]:
        """Step 2 chronological context via ``GET /api/timeline``."""
        proj = validate_project(project)
        has_anchor = anchor is not None
        has_query = isinstance(query, str) and bool(query.strip())
        if has_anchor and has_query:
            raise ValueError(
                "anchor and query are mutually exclusive for /api/timeline"
            )
        if not has_anchor and not has_query:
            raise ValueError("either anchor or query is required for /api/timeline")
        if has_anchor:
            if isinstance(anchor, bool) or not isinstance(anchor, int) or anchor <= 0:
                raise ValueError("anchor must be a positive integer")

        params: dict[str, Any] = {
            "project": proj,
            "depth_before": max(0, int(depth_before)),
            "depth_after": max(0, int(depth_after)),
        }
        if has_anchor:
            params["anchor"] = anchor
        else:
            params["query"] = query.strip()  # type: ignore[union-attr]

        ok, payload, err = self._request_json("GET", "/api/timeline", params=params)
        if not ok or not isinstance(payload, dict) or payload.get("isError") is True:
            return {
                "available": False,
                "error": "timeline_error" if (ok and isinstance(payload, dict) and payload.get("isError") is True) else err,
                "text": "",
                "ids": [],
                "content": [],
            }

        raw_content = payload.get("content")
        texts: list[str] = []
        if isinstance(raw_content, list):
            for block in raw_content:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    texts.append(block["text"])
        combined_text = "\n".join(texts)
        return {
            "available": True,
            "text": combined_text,
            "ids": parse_observation_ids(combined_text),
            "content": raw_content if isinstance(raw_content, list) else [],
        }

    def get_observations(
        self,
        ids: Sequence[int],
        *,
        project: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Step 3 batch fetch via ``POST /api/observations/batch``."""
        proj = validate_project(project)
        clean_ids: list[int] = []
        seen: set[int] = set()
        for raw_id in ids:
            if isinstance(raw_id, bool) or not isinstance(raw_id, int) or raw_id <= 0:
                continue
            if raw_id not in seen:
                seen.add(raw_id)
                clean_ids.append(raw_id)

        if not clean_ids:
            return []

        effective_limit = max(1, int(limit)) if limit is not None else len(clean_ids)
        ok, payload, _err = self._request_json(
            "POST",
            "/api/observations/batch",
            body={
                "ids": clean_ids,
                "project": proj,
                "countAccess": False,
                "limit": effective_limit,
            },
        )
        if not ok:
            return []

        if isinstance(payload, list):
            items = payload
        elif isinstance(payload, dict):
            items = payload.get("observations")
        else:
            items = []
        return _filter_by_project(items, proj)

    def recall(
        self,
        query: str,
        *,
        project: str,
        limit: int = 5,
        obs_type: str | None = None,
        include_semantic: bool = True,
        include_timeline: bool = False,
        depth_before: int = 2,
        depth_after: int = 2,
    ) -> ClaudeMemRecallResult:
        """Run the 3-step progressive disclosure flow for ``query``."""
        proj = validate_project(project)
        capped_limit = max(1, int(limit))
        search_res = self.search(
            query, project=proj, obs_type=obs_type, limit=capped_limit
        )
        available = bool(search_res.get("available", False))
        search_ids = _extract_observation_ids(search_res["observations"])

        ordered_ids: list[int] = list(search_ids)
        seen: set[int] = set(ordered_ids)

        semantic_ids: list[int] = []
        if include_semantic and len(ordered_ids) < capped_limit:
            sem_res = self.semantic_context(query, project=proj, limit=capped_limit)
            if sem_res.get("available") and not sem_res.get("skipped"):
                available = True
            semantic_ids = list(sem_res.get("ids") or [])
            for obs_id in semantic_ids:
                if obs_id not in seen:
                    seen.add(obs_id)
                    ordered_ids.append(obs_id)

        timeline_ids: list[int] = []
        timeline_text = ""
        if include_timeline and ordered_ids:
            tl_res = self.timeline(
                project=proj,
                anchor=ordered_ids[0],
                depth_before=depth_before,
                depth_after=depth_after,
            )
            timeline_text = str(tl_res.get("text") or "")
            timeline_ids = list(tl_res.get("ids") or [])
            for obs_id in timeline_ids:
                if obs_id not in seen:
                    seen.add(obs_id)
                    ordered_ids.append(obs_id)

        observations = self.get_observations(
            ordered_ids[:capped_limit], project=proj, limit=capped_limit
        )
        context_text = format_observations_context(observations)
        return ClaudeMemRecallResult(
            project=proj,
            query=query,
            available=available,
            observations=observations,
            search_ids=search_ids,
            semantic_ids=semantic_ids,
            timeline_ids=timeline_ids,
            timeline_text=timeline_text,
            context_text=context_text,
        )

    def save_memory(
        self,
        text: str,
        *,
        project: str,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        cwd: str | None = None,
        allow_save: bool | None = None,
    ) -> dict[str, Any]:
        """Explicitly save a redacted note via ``POST /api/memory/save``."""
        proj = validate_project(project)
        if not isinstance(text, str):
            raise ValueError("text must be a string")

        save_enabled = self._allow_save if allow_save is None else bool(allow_save)
        if not save_enabled:
            return {
                "saved": False,
                "skipped": True,
                "reason": "save_disabled",
            }

        redacted_text = redact_secrets(text).strip()
        if not redacted_text:
            return {
                "saved": False,
                "skipped": True,
                "reason": "empty_after_redaction",
            }

        body: dict[str, Any] = {
            "text": redacted_text,
            "project": proj,
        }
        if isinstance(title, str) and title.strip():
            redacted_title = redact_secrets(title).strip()
            if redacted_title:
                body["title"] = redacted_title
        if metadata is not None:
            body["metadata"] = redact_payload_value(metadata)
        if isinstance(cwd, str) and cwd.strip():
            body["cwd"] = cwd.strip()

        ok, payload, err = self._request_json("POST", "/api/memory/save", body=body)
        if not ok:
            return {"saved": False, "available": False, "error": err}
        if isinstance(payload, dict):
            if (
                payload.get("success") is False
                or payload.get("saved") is False
                or payload.get("ok") is False
            ):
                return {"saved": False, "available": True, **payload}
            return {"saved": True, "available": True, **payload}
        return {"saved": True, "available": True, "payload": payload}


class ClaudeMemLightRAGBridge:
    """Opt-in bridge pairing LightRAG queries/ingestion with Claude-Mem."""

    def __init__(
        self,
        *,
        project: str | None = None,
        client: ClaudeMemClient | None = None,
        allow_save: bool = False,
    ) -> None:
        self._explicit_project = (
            validate_project(project) if project is not None else None
        )
        self.client = client or ClaudeMemClient(allow_save=allow_save)
        self._allow_save = bool(allow_save) or bool(getattr(self.client, "_allow_save", False))

    def _resolve_project(self, rag: Any = None) -> str:
        if self._explicit_project is not None:
            return self._explicit_project
        workspace = getattr(rag, "workspace", None) if rag is not None else None
        return validate_project(workspace)

    async def arecall_context(
        self,
        query: str,
        *,
        project: str | None = None,
        rag: Any = None,
        limit: int = 5,
        obs_type: str | None = None,
        include_timeline: bool = False,
    ) -> ClaudeMemRecallResult:
        """Asynchronously recall project-scoped Claude-Mem observations."""
        proj = (
            validate_project(project)
            if project is not None
            else self._resolve_project(rag)
        )
        return await asyncio.to_thread(
            self.client.recall,
            query,
            project=proj,
            limit=limit,
            obs_type=obs_type,
            include_timeline=include_timeline,
        )

    async def aquery_with_memory(
        self,
        rag: Any,
        query: str,
        param: QueryParam | None = None,
        *,
        memory_limit: int = 5,
        include_timeline: bool = False,
    ) -> Any:
        """Enrich ``QueryParam.user_prompt`` with recalled memory and run ``rag.aquery``."""
        proj = self._resolve_project(rag)
        base_param = param if param is not None else QueryParam()
        recall_result = await asyncio.to_thread(
            self.client.recall,
            query,
            project=proj,
            limit=memory_limit,
            include_timeline=include_timeline,
        )

        effective_param = base_param
        if recall_result.context_text:
            memory_block = (
                f"[Persistent Claude-Mem Context (project={proj})]\n"
                f"{recall_result.context_text}"
            )
            existing_prompt = (base_param.user_prompt or "").strip()
            combined_prompt = (
                f"{memory_block}\n\n{existing_prompt}"
                if existing_prompt
                else memory_block
            )
            effective_param = replace(base_param, user_prompt=combined_prompt)

        return await rag.aquery(query, param=effective_param)

    async def asave_note(
        self,
        text: str,
        *,
        project: str | None = None,
        rag: Any = None,
        title: str | None = None,
        metadata: dict[str, Any] | None = None,
        cwd: str | None = None,
        allow_save: bool | None = None,
    ) -> dict[str, Any]:
        """Explicit opt-in async save to Claude-Mem with secret redaction."""
        proj = (
            validate_project(project)
            if project is not None
            else self._resolve_project(rag)
        )
        effective_allow = self._allow_save if allow_save is None else bool(allow_save)
        return await asyncio.to_thread(
            self.client.save_memory,
            text,
            project=proj,
            title=title,
            metadata=metadata,
            cwd=cwd,
            allow_save=effective_allow,
        )

    async def aingest_memory(
        self,
        rag: Any,
        query: str,
        *,
        limit: int = 5,
    ) -> int:
        """Recall observations for ``query`` and ingest them via ``rag.ainsert``."""
        proj = self._resolve_project(rag)
        recall_result = await asyncio.to_thread(
            self.client.recall,
            query,
            project=proj,
            limit=limit,
        )
        if not recall_result.observations:
            return 0

        docs: list[str] = []
        file_paths: list[str] = []
        for obs in recall_result.observations:
            rendered = format_observations_context([obs])
            if not rendered:
                continue
            docs.append(rendered)
            obs_id = obs.get("id", "unknown")
            file_paths.append(f"claude-mem://{proj}/obs-{obs_id}")

        if not docs:
            return 0
        await rag.ainsert(docs, file_paths=file_paths)
        return len(docs)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="LightRAG <-> Claude-Mem progressive disclosure bridge",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help=f"Claude-Mem worker URL (default: {DEFAULT_CLAUDE_MEM_URL})",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Claude-Mem API token (or CLAUDE_MEM_TOKEN env)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Probe Claude-Mem worker health")
    sub.add_parser("mcp-config", help="Print pinned Claude-Mem MCP configs")

    recall_p = sub.add_parser("recall", help="Run 3-step progressive disclosure recall")
    recall_p.add_argument("--project", required=True, help="Claude-Mem project name")
    recall_p.add_argument("--query", required=True, help="Search query")
    recall_p.add_argument("--limit", type=int, default=5, help="Max observations")
    recall_p.add_argument(
        "--timeline", action="store_true", help="Include Step 2 timeline context"
    )

    save_p = sub.add_parser("save", help="Explicitly save a redacted memory note")
    save_p.add_argument("--project", required=True, help="Claude-Mem project name")
    save_p.add_argument("--text", required=True, help="Note text to save")
    save_p.add_argument("--title", default=None, help="Optional title")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for Claude-Mem health, recall, save, and MCP config."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "mcp-config":
        print_json(claude_mem_mcp_config(), indent=2)
        return 0

    try:
        client = ClaudeMemClient(base_url=args.base_url, token=args.token)
        if args.command == "health":
            res = client.health()
            print_json(res, indent=2)
            return 0 if res.get("ok") else 1
        if args.command == "recall":
            rec = client.recall(
                args.query,
                project=args.project,
                limit=args.limit,
                include_timeline=args.timeline,
            )
            print_json(
                {
                    "project": rec.project,
                    "query": rec.query,
                    "available": rec.available,
                    "search_ids": rec.search_ids,
                    "semantic_ids": rec.semantic_ids,
                    "timeline_ids": rec.timeline_ids,
                    "observations": rec.observations,
                    "context_text": rec.context_text,
                },
                indent=2,
            )
            return 0
        if args.command == "save":
            res = client.save_memory(
                args.text, project=args.project, title=args.title, allow_save=True
            )
            print_json(res, indent=2)
            return 0 if res.get("saved") or res.get("skipped") else 1
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
