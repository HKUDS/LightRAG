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
  ``len(query.strip()) >= 20`` and bypassed when ``obs_type`` is set or on security refusals.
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
import zlib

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
_SEMANTIC_MIN_QUERY_CHARS = 20
_MAX_JSON_DEPTH = 64
_MAX_JSON_INT_DIGITS = 4300
_MAX_OBS_ID_DIGITS = 20
_POSITIVE_HEALTH_STATUSES = frozenset({"ok", "healthy", "ready"})
_SECURITY_REFUSAL_ERRORS = frozenset({
    "redirect_blocked",
    "response_too_large",
    "invalid_content_length",
    "truncated_response",
    "invalid_compression",
    "invalid_json",
    "http_401",
    "http_403",
})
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

_USER_PROMPT_HEADING_RE = re.compile(
    r"^\s*(?:#{1,6}\s*|\*{1,2}|💬\s*)?User\s+Prompt\s+#\d+\b",
    re.IGNORECASE,
)
_TABLE_OBS_ID_RE = re.compile(
    r"^\s*\|\s*(?:\*\*|\[)?#(\d{1,20})(?:\*\*|\])?\s*\|"
)
_TABLE_CELL_ID_RE = re.compile(r"^(?:\*\*|\[)?#(\d{1,20})(?:\*\*|\])?$")
_TABLE_SEP_RE = re.compile(r"^\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?$")
_WORKER_TABLE_META_COLS = frozenset(
    {"title", "time", "date", "type", "summary", "read", "work", "t", "tokens", "created", "observation"}
)
_WORKER_OBS_TABLE_HEADERS = frozenset(
    {
        ("id", "time", "t", "title", "tokens"),
        ("id", "time", "t", "title", "read"),
        ("id", "time", "t", "title", "read", "work"),
    }
)
_STRUCTURAL_OBS_ID_RE = re.compile(
    r"^\s*(?:[-*•]|\d+\.)?\s*(?:\*\*|\[)?(?:Observation\s+)?#(\d{1,20})(?:\*\*|\])?(?=\s|$|[:\-–—.,;)\]])",
    re.IGNORECASE,
)
_SEMANTIC_LIST_ID_RE = re.compile(
    r"^\s*(?:[-*•]|\d+\.)\s*(?:\*\*|\[)?#(\d{1,20})\b"
)
_KEYWORD_FALLBACK_NOTICE_RE = re.compile(
    r"^(?:[ \t]*This search used keyword matching\.[^\n]*\n+)",
    re.IGNORECASE,
)
_QUERY_ECHO_OPEN_RE = re.compile(
    r"^(?:\s*#{1,6}\s+)?(?:Timeline\s+for\s+query:\s*|No\s+observations\s+found\s+matching\s+|Found\s+observation\s+matching\s+)(.*)$",
    re.IGNORECASE,
)
_QUERY_ECHO_NO_MATCH_END_RE = re.compile(r'"\.\s*Try\s+a\s+different\s+search\s+query\.?$', re.IGNORECASE)
_QUERY_ECHO_NO_CTX_END_RE = re.compile(r'",\s*but\s+no\s+timeline\s+context\s+available\b', re.IGNORECASE)
_QUERY_ECHO_PREFIXES = (
    "Timeline for query: ",
    "No observations found matching ",
    "Found observation matching ",
)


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


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _validate_token(token: str | None) -> str | None:
    if token is None:
        return None
    if not isinstance(token, str):
        raise ValueError("token must be a string")
    if _has_control_chars(token):
        raise ValueError("token must not contain control characters")
    cleaned = token.strip()
    if not cleaned:
        return None
    if not cleaned.isascii() or any(ord(ch) <= 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError("token must be printable ASCII without whitespace or control chars")
    return cleaned


def validate_project(project: str | None) -> str:
    """Validate and normalize a non-empty project name (fail closed)."""
    if not isinstance(project, str) or _has_control_chars(project):
        raise ValueError("project must be a valid single-line non-empty string")
    cleaned = project.strip()
    if not cleaned:
        raise ValueError("project must be a non-empty string")
    return cleaned


def validate_base_url(base_url: str, *, allow_remote: bool = False) -> str:
    """Validate worker URL, defaulting to loopback-only unless remote HTTPS opted in."""
    if not isinstance(base_url, str) or _has_control_chars(base_url) or any(ch.isspace() for ch in base_url.strip()):
        raise ValueError("base_url must be a clean single-line http(s) URL")
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise ValueError("base_url must be a non-empty http(s) URL")
    parsed = urllib.parse.urlsplit(cleaned)
    if "%" in (parsed.netloc or "") or "%" in (parsed.hostname or ""):
        raise ValueError("base_url must not contain percent-encoded hostnames")
    scheme = parsed.scheme.lower()
    if scheme not in _ALLOWED_SCHEMES or not parsed.netloc or not parsed.hostname:
        raise ValueError(f"Unsupported Claude-Mem base_url: {base_url!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("base_url must not contain embedded user:pass credentials")
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise ValueError("base_url must not contain path, query parameters, or fragments")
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


def _quote_delta(line: str) -> int:
    count = 0
    escaped = False
    for ch in line:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == '"':
            count += 1
    return count % 2


def _is_worker_timeline_table_header(stripped_line: str) -> int | None:
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    header_idx = next(
        (idx for idx, cell in enumerate(cells) if cell.lower() in {"id", "#"}),
        None,
    )
    if header_idx is not None and any(c.lower() in _WORKER_TABLE_META_COLS for c in cells):
        return header_idx
    return None


def _is_full_worker_obs_table_header(stripped_line: str) -> tuple[int, int] | None:
    if not stripped_line.startswith("|") or _TABLE_SEP_RE.match(stripped_line):
        return None
    cells = [c.strip().lower() for c in stripped_line.strip("|").split("|")]
    if tuple(cells) in _WORKER_OBS_TABLE_HEADERS:
        return 0, len(cells)
    return None


def _is_matching_table_separator(stripped_line: str, expected_cols: int) -> bool:
    if not _TABLE_SEP_RE.match(stripped_line):
        return False
    cells = [c.strip() for c in stripped_line.strip("|").split("|")]
    return len(cells) == expected_cols


def _is_prompt_section_break_heading(stripped: str) -> bool:
    return stripped.startswith("### ") or stripped.startswith("**🎯 #S")


def _is_worker_file_heading(stripped: str) -> bool:
    if not (stripped.startswith("**") and stripped.endswith("**") and len(stripped) > 4):
        return False
    if stripped.startswith("**Anchor:") or stripped.startswith("**Window:") or stripped.startswith("**🎯 #S"):
        return False
    return True


def _mask_timeline_query_echo(text: str, query: str | None) -> str:
    """Mask an exact echoed timeline query only in the response preamble."""
    if not text or not isinstance(query, str) or not query:
        return text
    stripped_lead = text.lstrip()
    lead_ws = text[: len(text) - len(stripped_lead)]
    notice = ""
    notice_match = _KEYWORD_FALLBACK_NOTICE_RE.match(stripped_lead)
    if notice_match is not None:
        notice = notice_match.group(0)
        stripped_lead = stripped_lead[len(notice) :]
    for heading_prefix in ("", "# ", "## ", "### "):
        for prefix in _QUERY_ECHO_PREFIXES:
            quoted = f'{heading_prefix}{prefix}"{query}"'
            if stripped_lead.startswith(quoted):
                return f'{lead_ws}{notice}{heading_prefix}{prefix}""{stripped_lead[len(quoted) :]}'
            plain = f"{heading_prefix}{prefix}{query}"
            if stripped_lead.startswith(plain):
                return f"{lead_ws}{notice}{heading_prefix}{prefix.rstrip()}{stripped_lead[len(plain) :]}"
    return text


def parse_observation_ids(text: str, *, query: str | None = None) -> list[int]:
    """Extract unique structural ``<=20``-digit ``#<id>`` IDs while isolating prompts & echoes."""
    if not isinstance(text, str) or not text:
        return []
    scan_text = _mask_timeline_query_echo(text, query)
    seen: set[int] = set()
    ids: list[int] = []
    in_fence = False
    in_preamble = True
    in_user_prompt = False
    saw_prompt_break = False
    saw_file_heading = False
    in_query_echo = False
    query_echo_quotes = 0
    pending_obs_header: tuple[int, int] | None = None
    table_id_col: int | None = None
    for line in scan_text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        if in_query_echo:
            if pending_obs_header is not None:
                id_col, expected_cols = pending_obs_header
                if _is_matching_table_separator(stripped, expected_cols):
                    in_query_echo = False
                    in_preamble = False
                    table_id_col = id_col
                    pending_obs_header = None
                    continue
                pending_obs_header = None
            full_header = _is_full_worker_obs_table_header(stripped)
            if full_header is not None:
                pending_obs_header = full_header
                continue
            query_echo_quotes += stripped.count('"')
            if _QUERY_ECHO_NO_MATCH_END_RE.search(stripped) or _QUERY_ECHO_NO_CTX_END_RE.search(stripped):
                in_query_echo = False
                continue
            if stripped.endswith('"') and query_echo_quotes % 2 == 0:
                in_query_echo = False
                continue
            if stripped.startswith("**Anchor:** Observation #") or stripped.startswith("**Window:** "):
                in_query_echo = False
            continue
        if _USER_PROMPT_HEADING_RE.match(line):
            in_preamble = False
            in_user_prompt = True
            saw_prompt_break = False
            saw_file_heading = False
            pending_obs_header = None
            table_id_col = None
            continue
        if in_user_prompt:
            if not stripped:
                saw_prompt_break = True
                saw_file_heading = False
                pending_obs_header = None
                continue
            if pending_obs_header is not None:
                id_col, expected_cols = pending_obs_header
                if _is_matching_table_separator(stripped, expected_cols):
                    in_user_prompt = False
                    saw_prompt_break = False
                    saw_file_heading = False
                    table_id_col = id_col
                    pending_obs_header = None
                    continue
                pending_obs_header = None
                saw_prompt_break = False
                saw_file_heading = False
                continue
            if saw_file_heading:
                full_header = _is_full_worker_obs_table_header(stripped)
                if full_header is not None:
                    pending_obs_header = full_header
                    continue
                saw_file_heading = False
                saw_prompt_break = False
                continue
            if saw_prompt_break:
                if _is_worker_file_heading(stripped):
                    saw_file_heading = True
                    continue
                if _is_prompt_section_break_heading(stripped):
                    continue
                saw_prompt_break = False
            continue
        if in_preamble:
            echo_match = _QUERY_ECHO_OPEN_RE.match(line)
            if echo_match is not None:
                rest = echo_match.group(1)
                rest_lstrip = rest.lstrip()
                rest_rstrip = rest.rstrip()
                if rest_lstrip.startswith('"'):
                    quote_count = rest_rstrip.count('"')
                    if (
                        _QUERY_ECHO_NO_MATCH_END_RE.search(rest_rstrip)
                        or _QUERY_ECHO_NO_CTX_END_RE.search(rest_rstrip)
                        or (rest_rstrip.endswith('"') and quote_count >= 2 and quote_count % 2 == 0)
                    ):
                        continue
                    in_query_echo = True
                    query_echo_quotes = quote_count
                    pending_obs_header = None
                    table_id_col = None
                    continue
                continue
        if not stripped:
            table_id_col = None
            continue
        if stripped.startswith("|"):
            in_preamble = False
            if _TABLE_SEP_RE.match(stripped):
                continue
            cells = [c.strip() for c in stripped.strip("|").split("|")]
            header_idx = _is_worker_timeline_table_header(stripped)
            if header_idx is not None:
                table_id_col = header_idx
                continue
            if table_id_col is not None and table_id_col < len(cells):
                cell_match = _TABLE_CELL_ID_RE.match(cells[table_id_col])
                if cell_match is not None:
                    raw_digits = cell_match.group(1)
                    if len(raw_digits) <= _MAX_OBS_ID_DIGITS:
                        obs_id = int(raw_digits)
                        if obs_id > 0 and obs_id not in seen:
                            seen.add(obs_id)
                            ids.append(obs_id)
                continue
            for idx in range(min(2, len(cells))):
                cell_match = _TABLE_CELL_ID_RE.match(cells[idx])
                if cell_match is not None:
                    raw_digits = cell_match.group(1)
                    if len(raw_digits) <= _MAX_OBS_ID_DIGITS:
                        obs_id = int(raw_digits)
                        if obs_id > 0 and obs_id not in seen:
                            seen.add(obs_id)
                            ids.append(obs_id)
                    break
            continue
        table_id_col = None
        if _is_prompt_section_break_heading(stripped) or _is_worker_file_heading(stripped):
            in_preamble = False
            continue
        if stripped.startswith(">"):
            continue
        m = _STRUCTURAL_OBS_ID_RE.match(line) or _SEMANTIC_LIST_ID_RE.match(line)
        if not m:
            continue
        in_preamble = False
        raw_digits = m.group(1)
        if not raw_digits or len(raw_digits) > _MAX_OBS_ID_DIGITS:
            continue
        obs_id = int(raw_digits)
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
        if isinstance(raw_id, int) and 0 < raw_id < 10**_MAX_OBS_ID_DIGITS and raw_id not in seen:
            seen.add(raw_id)
            ids.append(raw_id)
        elif isinstance(raw_id, str) and raw_id.isascii() and raw_id.isdigit() and len(raw_id) <= _MAX_OBS_ID_DIGITS:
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
        self._token: str | None = _validate_token(raw_token)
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

    def __repr__(self) -> str:
        tok = "***" if self._token else "None"
        return f"ClaudeMemClient(base_url={self.base_url!r}, token={tok})"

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
                if 300 <= status < 400:
                    return False, None, "redirect_blocked"
                headers = getattr(resp, "headers", None)
                expected_length: int | None = None
                if headers is not None:
                    get_all = getattr(headers, "get_all", None)
                    raw_cl_list = list(get_all("Content-Length") or []) if callable(get_all) else (
                        [headers.get("Content-Length")] if headers.get("Content-Length") is not None else []
                    )
                    if len(raw_cl_list) > 1:
                        return False, None, "invalid_content_length"
                    if raw_cl_list and raw_cl_list[0] is not None:
                        cl_str = str(raw_cl_list[0]).strip()
                        if not cl_str or not (cl_str.isascii() and cl_str.isdigit()):
                            return False, None, "invalid_content_length"
                        cl_norm = cl_str.lstrip("0") or "0"
                        if len(cl_norm) > _MAX_OBS_ID_DIGITS:
                            return False, None, "invalid_content_length"
                        expected_length = int(cl_norm)
                        if expected_length > _MAX_RESPONSE_BYTES:
                            return False, None, "response_too_large"
                    raw_enc = (headers.get("Content-Encoding") or "").strip().lower()
                else:
                    raw_enc = ""

                if raw_enc in {"", "identity"}:
                    encoding = None
                elif raw_enc in {"gzip", "x-gzip"}:
                    encoding = "gzip"
                elif raw_enc == "deflate":
                    encoding = "deflate"
                else:
                    return False, None, "invalid_compression"

                wire_total = 0
                decoded = bytearray()
                decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS) if encoding == "gzip" else None
                deflate_eof = False
                gzip_eof = False
                deflate_buffered = bytearray()

                while True:
                    chunk = resp.read(min(65536, _MAX_RESPONSE_BYTES - wire_total + 1))
                    if not chunk:
                        break
                    wire_total += len(chunk)
                    if wire_total > _MAX_RESPONSE_BYTES:
                        return False, None, "response_too_large"
                    if encoding is None:
                        decoded.extend(chunk)
                        if len(decoded) > _MAX_RESPONSE_BYTES:
                            return False, None, "response_too_large"
                    elif encoding == "deflate":
                        if deflate_eof:
                            return False, None, "invalid_compression"
                        if decompressor is None:
                            deflate_buffered.extend(chunk)
                            if len(deflate_buffered) < 2:
                                continue
                            pending = bytes(deflate_buffered)
                            deflate_buffered.clear()
                            try:
                                decompressor = zlib.decompressobj(zlib.MAX_WBITS)
                                out = decompressor.decompress(pending, _MAX_RESPONSE_BYTES - len(decoded) + 1)
                            except zlib.error:
                                decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                                out = decompressor.decompress(pending, _MAX_RESPONSE_BYTES - len(decoded) + 1)
                        else:
                            out = decompressor.decompress(chunk, _MAX_RESPONSE_BYTES - len(decoded) + 1)
                        decoded.extend(out)
                        if len(decoded) > _MAX_RESPONSE_BYTES or decompressor.unconsumed_tail:
                            return False, None, "response_too_large"
                        if decompressor.eof:
                            decoded.extend(decompressor.flush(_MAX_RESPONSE_BYTES - len(decoded) + 1))
                            if len(decoded) > _MAX_RESPONSE_BYTES:
                                return False, None, "response_too_large"
                            if decompressor.unused_data:
                                return False, None, "invalid_compression"
                            deflate_eof = True
                    else:
                        pending = chunk
                        while pending:
                            if decompressor is None:
                                decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
                                gzip_eof = False
                            out = decompressor.decompress(pending, _MAX_RESPONSE_BYTES - len(decoded) + 1)
                            decoded.extend(out)
                            if len(decoded) > _MAX_RESPONSE_BYTES or decompressor.unconsumed_tail:
                                return False, None, "response_too_large"
                            if decompressor.eof:
                                decoded.extend(decompressor.flush(_MAX_RESPONSE_BYTES - len(decoded) + 1))
                                if len(decoded) > _MAX_RESPONSE_BYTES:
                                    return False, None, "response_too_large"
                                gzip_eof = True
                                pending = decompressor.unused_data
                                decompressor = None
                            else:
                                gzip_eof = False
                                pending = b""

                if expected_length is not None and wire_total != expected_length:
                    return False, None, "truncated_response"
                if encoding == "deflate":
                    if deflate_buffered:
                        pending = bytes(deflate_buffered)
                        try:
                            decompressor = zlib.decompressobj(zlib.MAX_WBITS)
                            out = decompressor.decompress(pending, _MAX_RESPONSE_BYTES - len(decoded) + 1)
                        except zlib.error:
                            decompressor = zlib.decompressobj(-zlib.MAX_WBITS)
                            out = decompressor.decompress(pending, _MAX_RESPONSE_BYTES - len(decoded) + 1)
                        decoded.extend(out)
                        if len(decoded) > _MAX_RESPONSE_BYTES or decompressor.unconsumed_tail:
                            return False, None, "response_too_large"
                        if decompressor.eof:
                            deflate_eof = True
                            if decompressor.unused_data:
                                return False, None, "invalid_compression"
                    if decompressor is None or not deflate_eof:
                        return False, None, "invalid_compression"
                elif encoding == "gzip":
                    if decompressor is not None and not gzip_eof:
                        return False, None, "invalid_compression"
                raw_bytes = bytes(decoded)
        except urllib.error.HTTPError as exc:
            logger.warning(f"Claude-Mem HTTP {exc.code} on {method} {path}")
            if 300 <= exc.code < 400:
                return False, None, "redirect_blocked"
            return False, None, f"http_{exc.code}"
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            logger.warning(f"Claude-Mem offline on {method} {path}: {exc}")
            return False, None, str(exc)
        except zlib.error as exc:
            logger.warning(f"Claude-Mem invalid compressed stream on {method} {path}: {exc}")
            return False, None, "invalid_compression"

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
            # Strict JSON bounds: depth <= 64, int <= 4300 digits, reject NaN/Infinity
            depth = 0
            in_str = False
            esc = False
            n = len(raw)
            i = 0
            while i < n:
                ch = raw[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    i += 1
                    continue
                if ch == '"':
                    in_str = True
                elif ch in "{[":
                    depth += 1
                    if depth > _MAX_JSON_DEPTH:
                        raise ValueError("JSON nesting exceeds 64")
                elif ch in "}]" and depth > 0:
                    depth -= 1
                elif ch == "-" or ch.isdigit():
                    start = i + 1 if ch == "-" else i
                    if start < n and raw[start].isdigit():
                        end = start
                        while end < n and raw[end].isdigit():
                            end += 1
                        if end - start > _MAX_JSON_INT_DIGITS:
                            raise ValueError("JSON integer exceeds 4300 digits")
                        i = end
                        continue
                i += 1
            def _reject_non_finite(val: str) -> Any:
                raise ValueError(f"Non-finite JSON constant: {val}")
            def _bounded_int(val: str) -> int:
                d = val[1:] if val.startswith("-") else val
                if len(d) > _MAX_JSON_INT_DIGITS:
                    raise ValueError("JSON integer exceeds 4300 digits")
                return int(val)
            return True, json.loads(raw, parse_constant=_reject_non_finite, parse_int=_bounded_int), None
        except (json.JSONDecodeError, ValueError, RecursionError) as exc:
            logger.warning(f"Claude-Mem invalid JSON on {method} {path}: {exc}")
            return False, None, "invalid_json"

    def health(self) -> dict[str, Any]:
        """Probe ``GET /api/health`` requiring explicit positive confirmation."""
        ok, payload, err = self._request_json("GET", "/api/health", include_auth=False)
        if not ok:
            return {"ok": False, "status": "offline", "error": err or "unreachable"}
        if not isinstance(payload, dict):
            return {"ok": False, "status": "error", "error": "invalid_health_payload"}
        if (
            payload.get("isError") is True
            or payload.get("ok") is False
            or payload.get("success") is False
            or payload.get("healthy") is False
        ):
            return {**payload, "ok": False, "status": "error", "error": "health_refused"}
        raw_status = payload.get("status")
        status_str = str(raw_status).strip().lower() if isinstance(raw_status, str) else ""
        if not (payload.get("ok") is True or payload.get("healthy") is True or status_str in _POSITIVE_HEALTH_STATUSES):
            return {"ok": False, "status": "error", "error": "unconfirmed_health_payload"}
        return {"ok": True, **payload}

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
        if not ok or payload is None or (isinstance(payload, dict) and (payload.get("isError") is True or payload.get("ok") is False or payload.get("success") is False)):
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
        if len(trimmed) < _SEMANTIC_MIN_QUERY_CHARS:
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
        if not ok or not isinstance(payload, dict) or payload.get("isError") is True or payload.get("ok") is False or payload.get("success") is False:
            return {
                "available": False,
                "skipped": False,
                "error": err,
                "context": "",
                "count": 0,
                "ids": [],
            }
        context = str(payload.get("context") or "")
        ids = parse_observation_ids(context, query=trimmed)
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
            "ids": parse_observation_ids(combined_text, query=query if has_query else None),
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
        has_obs_type = isinstance(obs_type, str) and bool(obs_type.strip())
        if include_semantic and not has_obs_type and search_res.get("error") not in _SECURITY_REFUSAL_ERRORS and len(ordered_ids) < capped_limit:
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
