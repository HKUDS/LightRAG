"""Fail-closed Streamable HTTP MCP example for battle.training with LightRAG.

Demonstrates how a LightRAG workflow can consume a remote Streamable HTTP
Model Context Protocol (MCP) server (``https://api.battle.training/mcp``) to
inspect arena documentation and index live rules, APIs, and starter controllers
into a LightRAG knowledge graph with least-privilege controls:

- Strict HTTPS endpoint validation (SSRF, credential, and private-IP rejection).
- Hardened HTTP client (TLS verification enabled, redirects disabled, explicit
  timeouts, ``trust_env=False`` by default, optional Bearer token via
  ``BATTLE_TRAINING_API_KEY``).
- Fail-closed tool partitioning:
  - 12 public read-only tools enabled by default (no API key required).
  - ``whoami`` enabled only when ``BATTLE_TRAINING_API_KEY`` is configured.
  - 7 non-financial write tools gated behind ``--enable-write-tools``.
  - ``set_payout_wallet`` and unrecognized remote tools permanently excluded.
  - Inline ``key`` arguments stripped from schemas and refused at runtime.
- Local JavaScript controller preflight validator + SHA-256 upload gate.
- Keyless ``--probe`` mode (zero API keys) and ``--ingest`` mode for LightRAG.

Usage:
    python examples/lightrag_battle_training_mcp_demo.py --probe --validate-starter armor
    OPENAI_API_KEY=... python examples/lightrag_battle_training_mcp_demo.py --ingest --theater armor
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import inspect
import ipaddress
import json
import os
import re
import sys
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

DEFAULT_MCP_URL = "https://api.battle.training/mcp"
MAX_CONTROLLER_BYTES = 262_144
VALID_THEATERS: frozenset[str] = frozenset({"armor", "sub", "air", "space"})
THEATER_SCOPED_TOOLS: frozenset[str] = frozenset(
    {"controller_api", "get_starter", "get_rules"}
)

PUBLIC_READ_TOOLS: frozenset[str] = frozenset(
    {
        "get_started",
        "controller_api",
        "get_starter",
        "get_starter_sub",
        "get_rules",
        "get_bot",
        "get_ladder",
        "list_matches",
        "get_match",
        "list_ladders",
        "get_cup",
        "get_live",
    }
)

AUTHENTICATED_READ_TOOLS: frozenset[str] = frozenset({"whoami"})

WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "create_account",
        "create_bot",
        "set_bot_x",
        "set_operator_x",
        "upload_version",
        "enrol_ladder",
        "scrimmage",
    }
)

PERMANENTLY_EXCLUDED_TOOLS: frozenset[str] = frozenset({"set_payout_wallet"})

ALL_KNOWN_TOOLS: frozenset[str] = (
    PUBLIC_READ_TOOLS
    | AUTHENTICATED_READ_TOOLS
    | WRITE_TOOLS
    | PERMANENTLY_EXCLUDED_TOOLS
)

_LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})
_DISALLOWED_HOST_SUFFIXES: tuple[str, ...] = (
    ".localhost",
    ".local",
    ".localdomain",
    ".internal",
    ".home.arpa",
    ".lan",
)
_DNS_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_CONTROL_OR_SPACE_RE = re.compile(r"[\x00-\x20\x7f]")
_AMBIGUOUS_IPV4_LABEL_RE = re.compile(r"^(?:0x[0-9a-f]+|0[0-7]+|\d+)$", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(
    r"```(?:js|javascript)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE
)

_TICK_DECLARATION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bfunction\s+tick\s*\("),
    re.compile(r"\b(?:const|let|var)\s+tick\s*="),
    re.compile(r"\bglobalThis\.tick\s*="),
    re.compile(
        r"(?:^|[;,{\s])tick\s*=\s*(?:async\s+)?(?:function\b|\(|[A-Za-z_$][\w$]*\s*=>)"
    ),
    re.compile(
        r"(?:^|[,{\s])tick\s*:\s*(?:async\s+)?(?:function\b|\(|[A-Za-z_$][\w$]*\s*=>)"
    ),
    re.compile(r"(?:^|[;{\s])(?:async\s+)?tick\s*\([^)]*\)\s*\{"),
)

_FORBIDDEN_HOST_APIS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("fetch", re.compile(r"\bfetch\s*\(")),
    ("XMLHttpRequest", re.compile(r"\bXMLHttpRequest\b")),
    ("WebSocket", re.compile(r"\bWebSocket\b")),
    ("require", re.compile(r"\brequire\s*\(")),
    ("dynamic import", re.compile(r"\bimport\s*\(")),
    ("process", re.compile(r"\bprocess\s*\.")),
    ("eval", re.compile(r"\beval\s*\(")),
    ("Function constructor", re.compile(r"\bnew\s+Function\b|\bFunction\s*\(")),
    ("window", re.compile(r"\bwindow\s*\.")),
    ("document", re.compile(r"\bdocument\s*\.")),
    ("child_process", re.compile(r"\bchild_process\b")),
    ("setTimeout", re.compile(r"\bsetTimeout\s*\(")),
    ("setInterval", re.compile(r"\bsetInterval\s*\(")),
)


@dataclass(frozen=True)
class ToolPartition:
    """Fail-closed partition of remote MCP tools by privilege level."""

    enabled: tuple[str, ...]
    read_only_enabled: tuple[str, ...]
    write_enabled: tuple[str, ...]
    disabled_write: tuple[str, ...]
    disabled_auth_read: tuple[str, ...]
    permanently_excluded: tuple[str, ...]
    unrecognized: tuple[str, ...]

    @property
    def payout_wallet_blocked(self) -> bool:
        return "set_payout_wallet" not in self.enabled


@dataclass(frozen=True)
class ControllerValidationResult:
    """Result of local JavaScript controller preflight validation."""

    ok: bool
    sha256: str
    byte_length: int
    theater: str | None = None
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass
class ControllerUploadGate:
    """Requires a controller digest to pass local validation before upload_version."""

    approved_digests: set[str] = field(default_factory=set)

    def validate_and_approve(
        self,
        source: str,
        *,
        theater: str | None = None,
    ) -> ControllerValidationResult:
        result = validate_controller_source(source, theater=theater)
        if result.ok:
            self.approved_digests.add(result.sha256)
        return result

    def require_approved(self, source: str) -> str:
        if not isinstance(source, str):
            raise PermissionError("upload_version requires a string controller source.")
        digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
        if digest not in self.approved_digests:
            raise PermissionError(
                "Refusing upload_version: controller source has not passed local "
                "validate_controller_source() in this session."
            )
        return digest


def _is_raw_or_ambiguous_ip(host: str) -> bool:
    """Return True if host is an IP literal, mapped IPv6, or numeric/octal IPv4."""
    stripped = host.strip("[]")
    try:
        ipaddress.ip_address(stripped)
        return True
    except ValueError:
        pass
    labels = stripped.split(".")
    return bool(
        labels and all(_AMBIGUOUS_IPV4_LABEL_RE.match(label) for label in labels)
    )


def validate_mcp_url(url: str, *, allow_insecure_local: bool = False) -> str:
    """Validate a Streamable HTTP MCP URL fail-closed against SSRF and smuggling."""
    if not isinstance(url, str) or not url:
        raise ValueError("MCP URL must be a non-empty string.")
    if _CONTROL_OR_SPACE_RE.search(url) or "\\" in url:
        raise ValueError(
            "MCP URL must not contain whitespace, control characters, or backslashes."
        )

    parsed = urlsplit(url)
    scheme = parsed.scheme.lower()
    if (
        parsed.username is not None
        or parsed.password is not None
        or "@" in parsed.netloc
    ):
        raise ValueError("MCP URL must not embed credentials.")
    if parsed.fragment:
        raise ValueError("MCP URL must not contain a fragment.")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("MCP URL contains an invalid port.") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ValueError("MCP URL port must be between 1 and 65535.")

    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("MCP URL must include a hostname.")

    is_loopback = host in _LOOPBACK_HOSTS
    if scheme == "http":
        if not (allow_insecure_local and is_loopback):
            raise ValueError(
                "Insecure http:// MCP URLs require allow_insecure_local=True "
                "and a loopback host."
            )
        return url

    if scheme != "https":
        raise ValueError(
            f"Unsupported MCP URL scheme {scheme!r}; only https:// is allowed."
        )

    if allow_insecure_local and is_loopback:
        return url

    if is_loopback or _is_raw_or_ambiguous_ip(host):
        raise ValueError(
            f"MCP URL host {host!r} must be a public DNS hostname, not a raw IP or loopback."
        )

    if any(
        host == suffix.lstrip(".") or host.endswith(suffix)
        for suffix in _DISALLOWED_HOST_SUFFIXES
    ):
        raise ValueError(f"MCP URL host {host!r} is a local or internal hostname.")

    if host.endswith(".") or ".." in host or "." not in host:
        raise ValueError(
            f"MCP URL host {host!r} must be a fully-qualified public hostname."
        )

    labels = host.split(".")
    if len(host) > 253 or any(not _DNS_LABEL_RE.match(label) for label in labels):
        raise ValueError(f"MCP URL host {host!r} contains invalid DNS labels.")

    return url


def normalize_api_key(api_key: str | None) -> str | None:
    """Validate optional API key before placing it in an Authorization header."""
    if api_key is None:
        return None
    if not isinstance(api_key, str):
        raise TypeError("BATTLE_TRAINING_API_KEY must be a string.")
    cleaned = api_key.strip()
    if not cleaned:
        return None
    if _CONTROL_OR_SPACE_RE.search(cleaned):
        raise ValueError(
            "BATTLE_TRAINING_API_KEY must not contain whitespace or control characters."
        )
    return cleaned


def _resolve_http_module() -> Any:
    """Return the httpx-compatible module expected by the installed MCP SDK."""
    try:
        import mcp.client.streamable_http as streamable_mod

        sdk_http = getattr(streamable_mod, "httpx2", None)
        if sdk_http is not None:
            return sdk_http
    except ImportError:
        pass
    try:
        import httpx2

        return httpx2
    except ImportError:
        import httpx

        return httpx


def build_streamable_http_client(
    url: str = DEFAULT_MCP_URL,
    *,
    api_key: str | None = None,
    allow_insecure_local: bool = False,
    trust_env: bool = False,
    http_module: Any | None = None,
) -> Any:
    """Construct a hardened AsyncClient (httpx2 on mcp>=2, httpx on mcp<2)."""
    validate_mcp_url(url, allow_insecure_local=allow_insecure_local)
    clean_key = normalize_api_key(api_key)
    headers: dict[str, str] = {
        "Accept": "application/json, text/event-stream",
        "User-Agent": "lightrag-battle-training-mcp/0.1",
    }
    if clean_key is not None:
        headers["Authorization"] = f"Bearer {clean_key}"

    mod = http_module if http_module is not None else _resolve_http_module()
    return mod.AsyncClient(
        headers=headers,
        timeout=mod.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0),
        follow_redirects=False,
        verify=True,
        trust_env=trust_env,
    )


def _extract_tool_name(tool: Any) -> str:
    if isinstance(tool, str):
        return tool
    if isinstance(tool, Mapping) and isinstance(tool.get("name"), str):
        return tool["name"]
    name = getattr(tool, "name", None)
    if isinstance(name, str):
        return name
    raise TypeError(f"Unsupported tool representation: {type(tool).__name__}")


def classify_arena_tools(
    tools: Sequence[Any],
    *,
    has_api_key: bool = False,
    enable_write_tools: bool = False,
) -> ToolPartition:
    """Partition remote MCP tools fail-closed by privilege and allowlist."""
    read_only_enabled: list[str] = []
    write_enabled: list[str] = []
    disabled_write: list[str] = []
    disabled_auth_read: list[str] = []
    permanently_excluded: list[str] = []
    unrecognized: list[str] = []

    seen: set[str] = set()
    for tool in tools:
        name = _extract_tool_name(tool)
        if name in seen:
            continue
        seen.add(name)

        if name in PERMANENTLY_EXCLUDED_TOOLS:
            permanently_excluded.append(name)
        elif name in PUBLIC_READ_TOOLS:
            read_only_enabled.append(name)
        elif name in AUTHENTICATED_READ_TOOLS:
            if has_api_key:
                read_only_enabled.append(name)
            else:
                disabled_auth_read.append(name)
        elif name in WRITE_TOOLS:
            if enable_write_tools and has_api_key:
                write_enabled.append(name)
            else:
                disabled_write.append(name)
        else:
            unrecognized.append(name)

    enabled = tuple(read_only_enabled + write_enabled)
    return ToolPartition(
        enabled=enabled,
        read_only_enabled=tuple(read_only_enabled),
        write_enabled=tuple(write_enabled),
        disabled_write=tuple(disabled_write),
        disabled_auth_read=tuple(disabled_auth_read),
        permanently_excluded=tuple(permanently_excluded),
        unrecognized=tuple(unrecognized),
    )


def strip_key_from_mcp_tool(tool: Any) -> dict[str, Any]:
    """Return a sanitized copy of an MCP tool dict with ``key`` removed from its schema."""
    if isinstance(tool, Mapping):
        data = copy.deepcopy(dict(tool))
    elif hasattr(tool, "model_dump"):
        data = copy.deepcopy(tool.model_dump(by_alias=True))
    else:
        schema = getattr(tool, "inputSchema", None)
        if schema is None:
            schema = getattr(tool, "input_schema", None)
        data = {
            "name": _extract_tool_name(tool),
            "description": getattr(tool, "description", "") or "",
            "inputSchema": copy.deepcopy(schema) if isinstance(schema, Mapping) else {},
        }

    for schema_key in ("inputSchema", "input_schema"):
        schema_obj = data.get(schema_key)
        if isinstance(schema_obj, dict):
            props = schema_obj.get("properties")
            if isinstance(props, dict):
                props.pop("key", None)
            req = schema_obj.get("required")
            if isinstance(req, list):
                schema_obj["required"] = [item for item in req if item != "key"]

    return data


def reject_inline_key_arg(tool_name: str, arguments: Mapping[str, Any] | None) -> None:
    """Refuse inline ``key`` arguments so credentials only travel via Bearer headers."""
    if arguments and "key" in arguments:
        raise PermissionError(
            f"Refusing inline 'key' argument on tool {tool_name!r}; configure "
            "BATTLE_TRAINING_API_KEY via the Authorization: Bearer header instead."
        )


def strip_js_comments_and_strings(source: str) -> str:
    """Strip JS comments and string/template text while preserving code and ``${...}``."""
    out: list[str] = []
    i = 0
    n = len(source)
    template_expr_depths: list[int] = []

    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""

        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            out.append(" ")
            continue

        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                i += 1
            i = min(n, i + 2)
            out.append(" ")
            continue

        if ch in ("'", '"'):
            quote = ch
            i += 1
            while i < n:
                c = source[i]
                if c == "\\":
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                i += 1
            out.append(" ")
            continue

        if ch == "`":
            i = _consume_template_segment(source, i + 1, out, template_expr_depths)
            continue

        if template_expr_depths:
            if ch == "{":
                template_expr_depths[-1] += 1
                out.append(ch)
                i += 1
                continue
            if ch == "}":
                template_expr_depths[-1] -= 1
                if template_expr_depths[-1] == 0:
                    template_expr_depths.pop()
                    out.append(" ")
                    i = _consume_template_segment(
                        source, i + 1, out, template_expr_depths
                    )
                    continue
                out.append(ch)
                i += 1
                continue

        out.append(ch)
        i += 1

    return "".join(out)


def _consume_template_segment(
    source: str,
    start: int,
    out: list[str],
    template_expr_depths: list[int],
) -> int:
    i = start
    n = len(source)
    while i < n:
        c = source[i]
        if c == "\\":
            i += 2
            continue
        if c == "`":
            out.append(" ")
            return i + 1
        if c == "$" and i + 1 < n and source[i + 1] == "{":
            template_expr_depths.append(1)
            out.append(" ")
            return i + 2
        i += 1
    out.append(" ")
    return n


def validate_controller_source(
    source: str,
    *,
    theater: str | None = None,
) -> ControllerValidationResult:
    """Validate a battle.training JavaScript controller locally before upload."""
    if theater is not None and theater not in VALID_THEATERS:
        raise ValueError(
            f"Unsupported theater {theater!r}; choose from {sorted(VALID_THEATERS)}."
        )

    if not isinstance(source, str):
        return ControllerValidationResult(
            ok=False,
            sha256="",
            byte_length=0,
            theater=theater,
            errors=("Controller source must be a UTF-8 string.",),
        )

    encoded = source.encode("utf-8")
    digest = hashlib.sha256(encoded).hexdigest()
    byte_length = len(encoded)
    errors: list[str] = []
    warnings: list[str] = []

    if byte_length == 0 or not source.strip():
        errors.append("Controller source is empty.")
    if byte_length > MAX_CONTROLLER_BYTES:
        errors.append(
            f"Controller source is {byte_length} bytes, exceeding the "
            f"{MAX_CONTROLLER_BYTES}-byte limit."
        )

    executable = strip_js_comments_and_strings(source)
    if byte_length > 0 and source.strip():
        if not any(
            pattern.search(executable) for pattern in _TICK_DECLARATION_PATTERNS
        ):
            errors.append(
                "Controller must define a tick(...) handler (e.g. function tick(state) { ... })."
            )

        for label, pattern in _FORBIDDEN_HOST_APIS:
            if pattern.search(executable):
                errors.append(
                    f"Forbidden host or sandbox-escape API referenced: {label}."
                )

        if theater == "armor" and "terrainSpeed" not in executable:
            warnings.append(
                "Season 3 Armor controllers should check h.rules.terrainSpeed[terrainClass] "
                "instead of hardcoding impassable terrain IDs."
            )

    return ControllerValidationResult(
        ok=not errors,
        sha256=digest,
        byte_length=byte_length,
        theater=theater,
        errors=tuple(errors),
        warnings=tuple(warnings),
    )


def extract_tool_text(result: Any) -> str:
    """Extract concatenated text blocks from an MCP ``CallToolResult``."""
    if isinstance(result, str):
        return result
    content = (
        result.get("content")
        if isinstance(result, Mapping)
        else getattr(result, "content", None)
    )
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts: list[str] = []
        for item in content:
            text = (
                item.get("text")
                if isinstance(item, Mapping)
                else getattr(item, "text", None)
            )
            if isinstance(text, str):
                parts.append(text)
        if parts:
            return "\n".join(parts)
    if isinstance(result, Mapping):
        return json.dumps(result, ensure_ascii=False)
    return str(result)


def extract_starter_source(raw_text: str) -> str:
    """Extract JavaScript controller source from raw or markdown-fenced starter output."""
    stripped = raw_text.strip()
    if not stripped:
        return ""
    if stripped.startswith("{"):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, Mapping):
            for key in ("source", "code", "starter", "script"):
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    return value
    fenced = _CODE_FENCE_RE.findall(raw_text)
    if fenced:
        return max(fenced, key=len)
    return raw_text


class SafeBattleTrainingSession:
    """Least-privilege wrapper around an initialized MCP ``ClientSession``."""

    def __init__(
        self,
        session: Any,
        raw_tools: Sequence[Any],
        *,
        has_api_key: bool = False,
        enable_write_tools: bool = False,
        default_theater: str | None = None,
        upload_gate: ControllerUploadGate | None = None,
    ) -> None:
        if default_theater is not None and default_theater not in VALID_THEATERS:
            raise ValueError(
                f"Unsupported theater {default_theater!r}; "
                f"choose from {sorted(VALID_THEATERS)}."
            )
        self._session = session
        self.default_theater = default_theater
        self.upload_gate = upload_gate or ControllerUploadGate()
        self.raw_tool_count = len(raw_tools)
        self.partition = classify_arena_tools(
            raw_tools,
            has_api_key=has_api_key,
            enable_write_tools=enable_write_tools,
        )
        allowed = set(self.partition.enabled)
        self.sanitized_tools: tuple[dict[str, Any], ...] = tuple(
            strip_key_from_mcp_tool(tool)
            for tool in raw_tools
            if _extract_tool_name(tool) in allowed
        )

    @property
    def key_param_exposed(self) -> bool:
        for tool in self.sanitized_tools:
            for schema_key in ("inputSchema", "input_schema"):
                schema = tool.get(schema_key)
                if isinstance(schema, Mapping):
                    props = schema.get("properties")
                    if isinstance(props, Mapping) and "key" in props:
                        return True
        return False

    async def call_tool(
        self,
        name: str,
        arguments: Mapping[str, Any] | None = None,
    ) -> Any:
        """Invoke an allowlisted MCP tool after enforcing inline-key and upload gates."""
        if name not in self.partition.enabled:
            raise PermissionError(
                f"Tool {name!r} is disabled by the fail-closed battle.training policy."
            )
        reject_inline_key_arg(name, arguments)

        prepared: dict[str, Any] = dict(arguments) if arguments else {}
        if (
            self.default_theater is not None
            and name in THEATER_SCOPED_TOOLS
            and "theater" not in prepared
        ):
            prepared["theater"] = self.default_theater

        if name == "upload_version":
            self.upload_gate.require_approved(prepared.get("source", ""))

        return await self._session.call_tool(name, prepared)


@asynccontextmanager
async def open_battle_training_session(
    url: str = DEFAULT_MCP_URL,
    *,
    api_key: str | None = None,
    allow_insecure_local: bool = False,
    trust_env: bool = False,
    enable_write_tools: bool = False,
    default_theater: str | None = None,
    upload_gate: ControllerUploadGate | None = None,
) -> AsyncIterator[SafeBattleTrainingSession]:
    """Open an initialized, least-privilege Streamable HTTP MCP session."""
    import mcp.client.streamable_http as streamable_mod
    from mcp import ClientSession

    validated_url = validate_mcp_url(url, allow_insecure_local=allow_insecure_local)
    clean_key = normalize_api_key(api_key)
    http_client = build_streamable_http_client(
        validated_url,
        api_key=clean_key,
        allow_insecure_local=allow_insecure_local,
        trust_env=trust_env,
    )

    try:
        new_api = getattr(streamable_mod, "streamable_http_client", None)
        if callable(new_api) and "http_client" in inspect.signature(new_api).parameters:
            transport_cm = new_api(validated_url, http_client=http_client)
        else:
            legacy_api = streamable_mod.streamablehttp_client
            headers = dict(http_client.headers)
            transport_cm = legacy_api(
                validated_url,
                headers=headers,
                timeout=30.0,
                sse_read_timeout=60.0,
                httpx_client_factory=lambda **_: http_client,
            )

        async with transport_cm as streams:
            read_stream, write_stream = streams[0], streams[1]
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_result = await session.list_tools()
                raw_tools = getattr(tools_result, "tools", tools_result)
                yield SafeBattleTrainingSession(
                    session,
                    raw_tools,
                    has_api_key=clean_key is not None,
                    enable_write_tools=enable_write_tools,
                    default_theater=default_theater,
                    upload_gate=upload_gate,
                )
    finally:
        await http_client.aclose()


async def probe_battle_training(
    url: str = DEFAULT_MCP_URL,
    *,
    api_key: str | None = None,
    allow_insecure_local: bool = False,
    trust_env: bool = False,
    enable_write_tools: bool = False,
    validate_starter_theater: str | None = None,
    session_opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Run a keyless (or Bearer-authenticated) fail-closed probe against battle.training."""
    if (
        validate_starter_theater is not None
        and validate_starter_theater not in VALID_THEATERS
    ):
        raise ValueError(
            f"Unsupported theater {validate_starter_theater!r}; "
            f"choose from {sorted(VALID_THEATERS)}."
        )

    opener = session_opener or open_battle_training_session
    async with opener(
        url,
        api_key=api_key,
        allow_insecure_local=allow_insecure_local,
        trust_env=trust_env,
        enable_write_tools=enable_write_tools,
        default_theater=validate_starter_theater,
    ) as safe_session:
        report: dict[str, Any] = {
            "url": validate_mcp_url(url, allow_insecure_local=allow_insecure_local),
            "total_tools": safe_session.raw_tool_count,
            "enabled_count": len(safe_session.partition.enabled),
            "enabled_tools": list(safe_session.partition.enabled),
            "payout_wallet_blocked": safe_session.partition.payout_wallet_blocked,
            "unrecognized": list(safe_session.partition.unrecognized),
            "key_param_exposed": safe_session.key_param_exposed,
        }

        if validate_starter_theater is not None:
            tool_name = (
                "get_starter_sub"
                if validate_starter_theater == "sub"
                and "get_starter_sub" in safe_session.partition.enabled
                else "get_starter"
            )
            args = (
                {}
                if tool_name == "get_starter_sub"
                else {"theater": validate_starter_theater}
            )
            raw_result = await safe_session.call_tool(tool_name, args)
            source = extract_starter_source(extract_tool_text(raw_result))
            validation = safe_session.upload_gate.validate_and_approve(
                source, theater=validate_starter_theater
            )
            report["starter_validation"] = {
                "theater": validate_starter_theater,
                "tool": tool_name,
                "ok": validation.ok,
                "byte_length": validation.byte_length,
                "sha256": validation.sha256,
                "errors": list(validation.errors),
                "warnings": list(validation.warnings),
            }

        return report


async def fetch_arena_documents(
    safe_session: SafeBattleTrainingSession,
    *,
    theater: str = "armor",
    include_ladders: bool = True,
) -> tuple[list[str], list[str]]:
    """Fetch public read-only battle.training MCP outputs formatted for LightRAG ingestion."""
    if theater not in VALID_THEATERS:
        raise ValueError(
            f"Unsupported theater {theater!r}; choose from {sorted(VALID_THEATERS)}."
        )

    calls: list[tuple[str, dict[str, Any], str]] = [
        ("get_started", {}, "battle.training/mcp/get_started"),
        ("get_rules", {"theater": theater}, f"battle.training/mcp/get_rules/{theater}"),
        (
            "controller_api",
            {"theater": theater},
            f"battle.training/mcp/controller_api/{theater}",
        ),
    ]
    if theater == "sub" and "get_starter_sub" in safe_session.partition.enabled:
        calls.append(("get_starter_sub", {}, "battle.training/mcp/get_starter_sub"))
    else:
        calls.append(
            (
                "get_starter",
                {"theater": theater},
                f"battle.training/mcp/get_starter/{theater}",
            )
        )
    if include_ladders and "list_ladders" in safe_session.partition.enabled:
        calls.append(("list_ladders", {}, "battle.training/mcp/list_ladders"))

    documents: list[str] = []
    file_paths: list[str] = []
    for tool_name, arguments, source_tag in calls:
        text = extract_tool_text(await safe_session.call_tool(tool_name, arguments))
        cleaned = text.strip()
        if cleaned:
            documents.append(f"# Source: {source_tag}\n\n{cleaned}")
            file_paths.append(source_tag)
    return documents, file_paths


def _create_default_lightrag(working_dir: str) -> Any:
    """Instantiate a local LightRAG instance backed by OpenAI models."""
    from lightrag import LightRAG
    from lightrag.llm.openai import gpt_4o_mini_complete, openai_embed

    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError(
            "OPENAI_API_KEY is required for --ingest mode unless a custom "
            "rag_factory is supplied."
        )
    os.makedirs(working_dir, exist_ok=True)
    return LightRAG(
        working_dir=working_dir,
        embedding_func=openai_embed,
        llm_model_func=gpt_4o_mini_complete,
    )


async def ingest_arena_into_lightrag(
    *,
    question: str,
    working_dir: str = "./battle_training_rag_storage",
    theater: str = "armor",
    query_mode: str = "hybrid",
    url: str = DEFAULT_MCP_URL,
    api_key: str | None = None,
    allow_insecure_local: bool = False,
    trust_env: bool = False,
    include_ladders: bool = True,
    session_opener: Callable[..., Any] | None = None,
    rag_factory: Callable[[str], Any] | None = None,
    query_param_factory: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Fetch battle.training MCP docs, index them into LightRAG, and run a query."""
    opener = session_opener or open_battle_training_session
    async with opener(
        url,
        api_key=api_key,
        allow_insecure_local=allow_insecure_local,
        trust_env=trust_env,
        enable_write_tools=False,
        default_theater=theater,
    ) as safe_session:
        documents, file_paths = await fetch_arena_documents(
            safe_session,
            theater=theater,
            include_ladders=include_ladders,
        )

    if query_param_factory is None:
        from lightrag import QueryParam

        query_param_factory = QueryParam

    factory = rag_factory or _create_default_lightrag
    rag = None
    try:
        rag = factory(working_dir)
        await rag.initialize_storages()
        if documents:
            await rag.ainsert(documents, file_paths=file_paths)
        answer = await rag.aquery(question, param=query_param_factory(mode=query_mode))
    finally:
        if rag is not None:
            await rag.finalize_storages()

    return {
        "theater": theater,
        "query_mode": query_mode,
        "documents_indexed": len(documents),
        "sources": file_paths,
        "question": question,
        "answer": answer,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Fail-closed Streamable HTTP MCP client and LightRAG ingestion example "
            "for https://api.battle.training/mcp."
        )
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_MCP_URL,
        help="Streamable HTTP MCP endpoint URL (default: %(default)s).",
    )
    parser.add_argument(
        "--allow-insecure-local",
        action="store_true",
        help="Allow http:// loopback URLs for local testing only.",
    )
    parser.add_argument(
        "--trust-env",
        action="store_true",
        help="Allow httpx/httpx2 to honor proxy and TLS environment variables.",
    )
    parser.add_argument(
        "--enable-write-tools",
        action="store_true",
        help="Opt in to the 7 non-financial write tools (requires BATTLE_TRAINING_API_KEY).",
    )
    parser.add_argument(
        "--probe",
        action="store_true",
        help="Run a keyless MCP tool-partition probe and print JSON output.",
    )
    parser.add_argument(
        "--validate-starter",
        choices=sorted(VALID_THEATERS),
        default=None,
        help="During --probe, fetch and locally preflight-validate a theater starter.",
    )
    parser.add_argument(
        "--ingest",
        action="store_true",
        help="Index public battle.training MCP docs into LightRAG and answer --question.",
    )
    parser.add_argument(
        "--theater",
        choices=sorted(VALID_THEATERS),
        default="armor",
        help="Arena theater to fetch during --ingest (default: %(default)s).",
    )
    parser.add_argument(
        "--working-dir",
        default="./battle_training_rag_storage",
        help="LightRAG storage working directory for --ingest.",
    )
    parser.add_argument(
        "--mode",
        default="hybrid",
        choices=("local", "global", "hybrid", "naive", "mix"),
        help="LightRAG QueryParam retrieval mode for --ingest (default: %(default)s).",
    )
    parser.add_argument(
        "--question",
        default="What tick() API inputs and tactical rules apply to this theater?",
        help="Question to ask LightRAG after --ingest.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if not args.probe and not args.ingest:
        args.probe = True

    api_key = os.environ.get("BATTLE_TRAINING_API_KEY")

    if args.probe:
        report = asyncio.run(
            probe_battle_training(
                args.url,
                api_key=api_key,
                allow_insecure_local=args.allow_insecure_local,
                trust_env=args.trust_env,
                enable_write_tools=args.enable_write_tools,
                validate_starter_theater=args.validate_starter,
            )
        )
        print(json.dumps(report, indent=2))
        return 0

    result = asyncio.run(
        ingest_arena_into_lightrag(
            question=args.question,
            working_dir=args.working_dir,
            theater=args.theater,
            query_mode=args.mode,
            url=args.url,
            api_key=api_key,
            allow_insecure_local=args.allow_insecure_local,
            trust_env=args.trust_env,
        )
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
