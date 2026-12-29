"""Tests for the opt-in LightRAG <-> Claude-Mem bridge (``lightrag.tools.claude_mem_bridge``)."""

from __future__ import annotations

from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import gzip
import json
import socket
import zlib
import threading
from typing import Any
import urllib.parse

import pytest

from lightrag.base import QueryParam
from lightrag.tools.claude_mem_bridge import (
    DEFAULT_USER_AGENT,
    HOSTED_MCP_URL,
    PINNED_MCP_PACKAGE,
    ClaudeMemClient,
    ClaudeMemLightRAGBridge,
    claude_mem_mcp_config,
    main,
    parse_observation_ids,
    redact_payload_value,
    redact_secrets,
)

pytestmark = pytest.mark.offline


class _LoopbackClaudeMemServer:
    """Thread-safe 127.0.0.1:0 mock implementing the verified Claude-Mem routes."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.batch_as_list = False
        self.status_override: dict[str, int] = {}
        self.raw_override: dict[str, bytes] = {}
        outer = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _record_and_dispatch(self, method: str) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                length = int(self.headers.get("Content-Length") or 0)
                raw_body = self.rfile.read(length) if length > 0 else b""
                json_body: Any = None
                if raw_body:
                    json_body = json.loads(raw_body.decode("utf-8"))

                headers_lower = {k.lower(): v for k, v in self.headers.items()}
                query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
                outer.requests.append(
                    {
                        "method": method,
                        "path": parsed.path,
                        "query": query,
                        "headers": headers_lower,
                        "body": json_body,
                    }
                )

                if parsed.path in outer.raw_override:
                    body_bytes = outer.raw_override[parsed.path]
                    self.send_response(outer.status_override.get(parsed.path, 200))
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body_bytes)))
                    self.end_headers()
                    self.wfile.write(body_bytes)
                    return

                if parsed.path in outer.status_override:
                    code = outer.status_override[parsed.path]
                    payload = json.dumps({"error": f"forced_{code}"}).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                status, resp = outer._route(method, parsed.path, query, json_body)
                payload = json.dumps(resp).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                self._record_and_dispatch("GET")

            def do_POST(self) -> None:
                self._record_and_dispatch("POST")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def _route(
        self,
        method: str,
        path: str,
        query: dict[str, list[str]],
        body: Any,
    ) -> tuple[int, Any]:
        if method == "GET" and path == "/api/health":
            return 200, {"status": "ok", "version": "17.18.1"}

        if method == "GET" and path == "/api/search":
            req_project = (query.get("project") or [""])[0]
            return 200, {
                "query": (query.get("query") or [""])[0],
                "observations": [
                    {"id": 101, "title": "Primary match", "project": req_project},
                    {"id": 999, "title": "Foreign leak", "project": "other-ws"},
                ],
                "sessions": [
                    {"id": 10, "project": req_project},
                    {"id": 99, "project": "other-ws"},
                ],
                "prompts": [
                    {"id": 20, "project": req_project},
                    {"id": 88, "project": "other-ws"},
                ],
                "totalResults": 6,
            }

        if method == "POST" and path == "/api/context/semantic":
            return 200, {
                "context": "## Relevant Past Work\n- #102 Graph design note\n- #101 Primary match",
                "count": 2,
            }

        if method == "GET" and path == "/api/timeline":
            return 200, {
                "content": [
                    {
                        "type": "text",
                        "text": "- #100 Before\n- #101 Anchor\n- #103 After",
                    }
                ]
            }

        if method == "POST" and path == "/api/observations/batch":
            req_project = body.get("project", "")
            rows = [
                {
                    "id": 101,
                    "type": "decision",
                    "title": "Use LightRAG mix mode",
                    "narrative": "Hybrid graph + vector retrieval selected.",
                    "project": req_project,
                },
                {
                    "id": 102,
                    "type": "discovery",
                    "title": "Semantic neighbor",
                    "text": "Neighboring observation from semantic fallback.",
                    "project": req_project,
                },
                {
                    "id": 103,
                    "type": "discovery",
                    "title": "Timeline neighbor",
                    "text": "Follow-up note from chronological timeline.",
                    "project": req_project,
                },
                {
                    "id": 999,
                    "type": "bugfix",
                    "title": "Cross-project leak",
                    "text": "Must be filtered out client-side.",
                    "project": "other-ws",
                },
            ]
            requested = set(body.get("ids") or [])
            matched = [r for r in rows if r["id"] in requested]
            if self.batch_as_list:
                return 200, matched
            return 200, {"observations": matched}

        if method == "POST" and path == "/api/memory/save":
            return 200, {"id": 501, "status": "saved", "project": body.get("project")}

        return 404, {"error": f"unexpected_route:{method}:{path}"}

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=2)


@pytest.fixture
def loopback_server():
    srv = _LoopbackClaudeMemServer()
    try:
        yield srv
    finally:
        srv.close()


def _assert_clean_headers(
    headers: dict[str, str], *, expected_token: str | None = None
) -> None:
    assert headers.get("user-agent") == DEFAULT_USER_AGENT
    for forbidden in ("origin", "referer"):
        assert forbidden not in headers
    for key in headers:
        assert not key.startswith("sec-fetch-")
    if expected_token is not None:
        assert headers.get("x-claude-mem-token") == expected_token
        assert headers.get("authorization") == f"Bearer {expected_token}"
    else:
        assert "x-claude-mem-token" not in headers
        assert "authorization" not in headers


@pytest.mark.parametrize("batch_as_list", [False, True])
def test_progressive_disclosure_recall_and_headers(loopback_server, batch_as_list):
    loopback_server.batch_as_list = batch_as_list
    client = ClaudeMemClient(base_url=loopback_server.base_url, token="tok-abc")

    health = client.health()
    assert health["ok"] is True

    result = client.recall(
        "lightrag graph retrieval",
        project="alpha-ws",
        limit=4,
        include_semantic=True,
        include_timeline=True,
    )

    assert result.available is True
    assert result.project == "alpha-ws"
    assert result.search_ids == [101]
    assert result.semantic_ids == [102, 101]
    assert result.timeline_ids == [100, 101, 103]
    returned_ids = [obs["id"] for obs in result.observations]
    assert returned_ids == [101, 102, 103]
    assert 999 not in returned_ids
    assert "#101 [decision] Use LightRAG mix mode" in result.context_text
    assert "Cross-project leak" not in result.context_text

    # Never auto-saves during recall
    paths = [(r["method"], r["path"]) for r in loopback_server.requests]
    assert paths == [
        ("GET", "/api/health"),
        ("GET", "/api/search"),
        ("POST", "/api/context/semantic"),
        ("GET", "/api/timeline"),
        ("POST", "/api/observations/batch"),
    ]

    # Header invariants
    _assert_clean_headers(loopback_server.requests[0]["headers"], expected_token=None)
    for req in loopback_server.requests[1:]:
        _assert_clean_headers(req["headers"], expected_token="tok-abc")

    # Search query params
    search_q = loopback_server.requests[1]["query"]
    assert search_q["format"] == ["json"]
    assert search_q["project"] == ["alpha-ws"]

    # Semantic body
    sem_body = loopback_server.requests[2]["body"]
    assert sem_body == {
        "q": "lightrag graph retrieval",
        "project": "alpha-ws",
        "limit": 4,
        "format": "index",
    }

    # Timeline mutual exclusivity params
    tl_q = loopback_server.requests[3]["query"]
    assert tl_q["anchor"] == ["101"]
    assert "query" not in tl_q

    # Batch MUST always send countAccess: false
    batch_body = loopback_server.requests[4]["body"]
    assert batch_body["countAccess"] is False
    assert batch_body["project"] == "alpha-ws"


def test_semantic_context_skips_short_queries(loopback_server):
    client = ClaudeMemClient(base_url=loopback_server.base_url)
    for short_q in ("", "a", "ab", "  xy  "):
        res = client.semantic_context(short_q, project="alpha-ws")
        assert res["skipped"] is True
        assert res["ids"] == []
    assert loopback_server.requests == []

    assert client.semantic_context("x" * 19, project="alpha-ws")["skipped"] is True
    res = client.semantic_context("lightrag graph retrieval", project="alpha-ws")
    assert res["skipped"] is False
    assert res["ids"] == [102, 101]
    assert len(loopback_server.requests) == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"anchor": 10, "query": "conflict"},
        {"anchor": None, "query": None},
        {"anchor": None, "query": "   "},
        {"anchor": 0, "query": None},
        {"anchor": True, "query": None},
    ],
)
def test_timeline_enforces_anchor_xor_query(loopback_server, kwargs):
    client = ClaudeMemClient(base_url=loopback_server.base_url)
    with pytest.raises(ValueError):
        client.timeline(project="alpha-ws", **kwargs)
    assert loopback_server.requests == []


def test_timeline_allows_query_only_when_anchor_omitted(loopback_server):
    client = ClaudeMemClient(base_url=loopback_server.base_url)
    res = client.timeline(
        project="alpha-ws", query="release plan", depth_before=1, depth_after=3
    )
    assert res["available"] is True
    assert res["ids"] == [100, 101, 103]
    tl_q = loopback_server.requests[0]["query"]
    assert tl_q["query"] == ["release plan"]
    assert "anchor" not in tl_q


@pytest.mark.parametrize("bad_project", [None, "", "   ", "\t\n"])
def test_fail_closed_on_empty_project(loopback_server, bad_project):
    client = ClaudeMemClient(base_url=loopback_server.base_url)
    with pytest.raises(ValueError, match="project"):
        client.search("q", project=bad_project)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="project"):
        client.semantic_context("query", project=bad_project)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="project"):
        client.timeline(project=bad_project, anchor=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="project"):
        client.get_observations([1], project=bad_project)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="project"):
        client.recall("query", project=bad_project)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="project"):
        client.save_memory("note", project=bad_project)  # type: ignore[arg-type]
    assert loopback_server.requests == []


@pytest.mark.parametrize(
    "raw_text, expected_absent, expected_present",
    [
        (
            "keep <private>outer <private>inner</private> tail</private> end",
            ["outer", "inner", "tail", "<private>", "</private>"],
            ["keep", "end"],
        ),
        (
            "start <pri<private>x</private>vate>reconstructed_secret</pri<private>y</private>vate> done",
            ["reconstructed_secret", "<private>", "</private>"],
            ["start", "done"],
        ),
        (
            "Body keep <private>dangling_secret\nline2",
            ["dangling_secret", "line2", "<private>"],
            ["Body keep "],
        ),
        (
            "pre <pri<private>x</private>vate>dangling_reconstructed",
            ["dangling_reconstructed", "<private>"],
            ["pre "],
        ),
        (
            "header Authorization: bEaReR super_secret_jwt_123 and bearer another_tok99",
            ["super_secret_jwt_123", "another_tok99"],
            ["Bearer [REDACTED]"],
        ),
        (
            "tokens sk-proj-abc12345678 ghp_secret123456 gho_oauth123456 AIzaSyAbcdef12345678 AKIAIOSFODNN7EXAMPLE xoxb-1234567890-abc",
            [
                "sk-proj-abc12345678",
                "ghp_secret123456",
                "gho_oauth123456",
                "AIzaSyAbcdef12345678",
                "AKIAIOSFODNN7EXAMPLE",
                "xoxb-1234567890-abc",
            ],
            ["[REDACTED_API_KEY]"],
        ),
        (
            "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
            ["MIIEowIBAAKCAQEA"],
            ["[REDACTED_PRIVATE_KEY]"],
        ),
    ],
)
def test_pre_save_redaction_patterns(raw_text, expected_absent, expected_present):
    redacted = redact_secrets(raw_text)
    for secret in expected_absent:
        assert secret not in redacted
    for marker in expected_present:
        assert marker in redacted


def test_save_memory_redacts_text_title_and_metadata(loopback_server):
    # Disabled by default: zero network calls without explicit opt-in
    default_client = ClaudeMemClient(base_url=loopback_server.base_url)
    blocked = default_client.save_memory("regular note", project="alpha-ws")
    assert blocked == {"saved": False, "skipped": True, "reason": "save_disabled"}
    assert loopback_server.requests == []

    client = ClaudeMemClient(base_url=loopback_server.base_url, allow_save=True)

    # Empty after <private> stripping (including unclosed dangling tags) must not hit network
    for all_private in (
        "<pri<private>x</private>vate>only secret</pri<private>y</private>vate>",
        "<private>dangling",
        "   <PRIVATE attr='1'>dangling_secret",
    ):
        skipped = client.save_memory(all_private, project="alpha-ws")
        assert skipped["saved"] is False
        assert skipped["skipped"] is True
    assert loopback_server.requests == []

    res = client.save_memory(
        "Deployed fix with BEARER topsecret_token_99 and <private>hidden</private> plus <private>dangling_body",
        project="alpha-ws",
        title="Key sk-ant-secret987654 <private>internal</private> <private>dangling_title",
        metadata={
            "auth": "bearer metadata_tok_42",
            "top": "keep <private>dangling_secret",
            "nested": [
                "ghp_nestedsecret12345",
                "<pri<private>a</private>vate>leak</pri<private>b</private>vate>",
                {"deep": "keep <private>dangling_deep"},
            ],
            "key keep <private>dangling_key": "val",
        },
        cwd="/workspace/alpha",
    )
    assert res["saved"] is True
    sent = loopback_server.requests[0]["body"]
    serialized = json.dumps(sent)
    for leaked in (
        "topsecret_token_99",
        "hidden",
        "dangling_body",
        "sk-ant-secret987654",
        "internal",
        "dangling_title",
        "metadata_tok_42",
        "ghp_nestedsecret12345",
        "leak",
        "dangling_secret",
        "dangling_deep",
        "dangling_key",
        "<private>",
    ):
        assert leaked not in serialized
    assert sent["title"] == "Key [REDACTED_API_KEY]"
    assert sent["metadata"]["top"] == "keep "
    assert sent["metadata"]["nested"][2] == {"deep": "keep "}
    assert sent["metadata"]["key keep "] == "val"
    assert sent["project"] == "alpha-ws"
    assert sent["cwd"] == "/workspace/alpha"


def test_offline_graceful_degradation(loopback_server):
    # Unreachable port (bind ephemeral socket and close it)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    offline_client = ClaudeMemClient(
        base_url=f"http://127.0.0.1:{closed_port}", timeout=0.5
    )
    assert offline_client.health()["ok"] is False
    rec = offline_client.recall("anything", project="alpha-ws", include_timeline=True)
    assert rec.available is False
    assert rec.observations == []
    assert rec.context_text == ""
    save_res = offline_client.save_memory("note", project="alpha-ws", allow_save=True)
    assert save_res["saved"] is False

    # HTTP 500 & malformed JSON degradation
    loopback_server.status_override["/api/search"] = 500
    loopback_server.raw_override["/api/context/semantic"] = b"{not-json"
    degraded = ClaudeMemClient(base_url=loopback_server.base_url)
    rec2 = degraded.recall("lightrag", project="alpha-ws")
    assert rec2.available is False
    assert rec2.observations == []


def test_invalid_base_url_and_metadata_redaction_helper():
    with pytest.raises(ValueError):
        ClaudeMemClient(base_url="file:///etc/passwd")
    with pytest.raises(ValueError):
        ClaudeMemClient(base_url="https://user:pass@127.0.0.1:37777")
    with pytest.raises(ValueError):
        ClaudeMemClient(base_url="https://example.com")
    with pytest.raises(ValueError):
        ClaudeMemClient(base_url="http://example.com", allow_remote=True)
    remote = ClaudeMemClient(base_url="https://cmem.example.com", allow_remote=True)
    assert remote.base_url == "https://cmem.example.com"
    with pytest.raises(ValueError):
        ClaudeMemClient(base_url="http://127.0.0.1:37777", token="bad\ntoken")
    assert redact_payload_value({"Bearer secret123": ("sk-1234567890", 42)}) == {
        "Bearer [REDACTED]": ["[REDACTED_API_KEY]", 42]
    }
    # Quote-aware linear <private> scanner + non-alphanumeric secret boundaries
    assert redact_secrets('ok <private note="a>b">secret</private> end') == "ok  end"
    assert redact_secrets("<private " * 4000) == ""
    assert "sk-proj_12345678" not in redact_secrets("env_sk-proj_12345678")
    assert parse_observation_ids(
        "User Prompt #999\n- #888 fake\n\n**lightrag/tools/claude_mem_bridge.py**\n"
        "| ID | Time | T | Title | Tokens |\n"
        "|----|------|---|-------|--------|\n"
        "| #101 | 10:00 | 🟣 | fix | ~10 |\n"
        "| #102 | 10:05 | 🔵 | test | ~12 |\n"
    ) == [101, 102]


@dataclass
class _FakeLightRAG:
    workspace: str
    queries: list[tuple[str, QueryParam]]
    inserts: list[tuple[list[str], list[str]]]

    async def aquery(self, query: str, param: QueryParam | None = None) -> str:
        used = param if param is not None else QueryParam()
        self.queries.append((query, used))
        return f"answer:{used.user_prompt or ''}"

    async def ainsert(
        self, docs: list[str], *, file_paths: list[str] | None = None
    ) -> None:
        self.inserts.append((docs, file_paths or []))


async def test_lightrag_bridge_aquery_ingest_and_offline_fallback(loopback_server):
    rag = _FakeLightRAG(workspace="alpha-ws", queries=[], inserts=[])
    client = ClaudeMemClient(base_url=loopback_server.base_url)
    bridge = ClaudeMemLightRAGBridge(client=client)

    caller_param = QueryParam(mode="mix", user_prompt="Be concise.")
    out = await bridge.aquery_with_memory(rag, "lightrag graph retrieval", param=caller_param)
    assert "[Persistent Claude-Mem Context (project=alpha-ws)]" in out
    assert "#101 [decision] Use LightRAG mix mode" in out
    assert "Be concise." in out
    # Caller's QueryParam stays unmutated
    assert caller_param.user_prompt == "Be concise."
    # Only read routes called during aquery_with_memory
    assert all(r["path"] != "/api/memory/save" for r in loopback_server.requests)

    # Explicit opt-in ingest to LightRAG
    ingested = await bridge.aingest_memory(rag, "lightrag graph retrieval", limit=2)
    assert ingested == 2
    assert len(rag.inserts) == 1
    assert rag.inserts[0][1] == [
        "claude-mem://alpha-ws/obs-101",
        "claude-mem://alpha-ws/obs-102",
    ]

    # Explicit opt-in save note (using rag.workspace fallback, and fail closed when omitted)
    with pytest.raises(ValueError, match="project"):
        await bridge.asave_note("Missing project fails closed")
    saved = await bridge.asave_note(
        "Finding with bearer secret_tok_999", rag=rag, allow_save=True
    )
    assert saved["saved"] is True
    assert "secret_tok_999" not in json.dumps(loopback_server.requests[-1]["body"])

    # Empty workspace & project fails closed
    empty_rag = _FakeLightRAG(workspace="  ", queries=[], inserts=[])
    with pytest.raises(ValueError, match="project"):
        await bridge.aquery_with_memory(empty_rag, "query")

    # Offline fallback keeps LightRAG query working
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        dead_port = sock.getsockname()[1]
    offline_bridge = ClaudeMemLightRAGBridge(
        client=ClaudeMemClient(base_url=f"http://127.0.0.1:{dead_port}", timeout=0.5)
    )
    fallback = await offline_bridge.aquery_with_memory(rag, "q", param=caller_param)
    assert fallback == "answer:Be concise."


def test_mcp_config_and_cli(loopback_server, capsys):
    cfg = claude_mem_mcp_config()
    assert cfg["local_stdio"]["command"] == "npx"
    assert cfg["local_stdio"]["args"] == ["-y", PINNED_MCP_PACKAGE, "mcp"]
    assert cfg["hosted_http"]["url"] == HOSTED_MCP_URL

    assert main(["mcp-config"]) == 0
    cli_cfg = json.loads(capsys.readouterr().out)
    assert cli_cfg["local_stdio"]["args"] == ["-y", "claude-mem@17.18.1", "mcp"]
    assert cli_cfg["hosted_http"]["url"] == "https://cmem.ai/api/mcp"

    assert main(["--base-url", loopback_server.base_url, "health"]) == 0
    health_out = json.loads(capsys.readouterr().out)
    assert health_out["ok"] is True

    assert (
        main(
            [
                "--base-url",
                loopback_server.base_url,
                "recall",
                "--project",
                "alpha-ws",
                "--query",
                "lightrag graph retrieval",
            ]
        )
        == 0
    )
    recall_out = json.loads(capsys.readouterr().out)
    assert recall_out["project"] == "alpha-ws"
    assert [o["id"] for o in recall_out["observations"]] == [101, 102]

    assert (
        main(
            [
                "--base-url",
                loopback_server.base_url,
                "save",
                "--project",
                "alpha-ws",
                "--text",
                "Note <private>secret</private>",
            ]
        )
        == 0
    )
    save_out = json.loads(capsys.readouterr().out)
    assert save_out["saved"] is True


def test_security_edge_cases_timeline_error_and_2xx_save_refusal(loopback_server):
    client = ClaudeMemClient(base_url=loopback_server.base_url, allow_save=True)
    # Timeline isError: true must fail closed
    loopback_server.raw_override["/api/timeline"] = json.dumps(
        {"isError": True, "content": [{"type": "text", "text": "#101 leaked"}]}
    ).encode("utf-8")
    tl = client.timeline(project="alpha-ws", anchor=101)
    assert tl["available"] is False
    assert tl["ids"] == []
    loopback_server.raw_override.pop("/api/timeline", None)

    # 2xx save refusal must report saved=False
    loopback_server.raw_override["/api/memory/save"] = json.dumps(
        {"success": False, "reason": "policy"}
    ).encode("utf-8")
    denied = client.save_memory("note", project="alpha-ws")
    assert denied["saved"] is False
    loopback_server.raw_override.pop("/api/memory/save", None)

    # obs_type vs result_type query params
    client.search("test", project="alpha-ws", obs_type="bugfix", result_type="observations")
    search_q = loopback_server.requests[-1]["query"]
    assert search_q["obs_type"] == ["bugfix"]
    assert search_q["type"] == ["observations"]



def test_hardened_37777_invariants_and_framing(loopback_server):
    client = ClaudeMemClient(base_url=loopback_server.base_url, token="tok-secret")
    assert "tok-secret" not in repr(client)

    with pytest.raises(ValueError):
        ClaudeMemClient(base_url="http://127.0.0.1%2e:37777")
    with pytest.raises(ValueError):
        ClaudeMemClient(base_url="http://127.0.0.1:37777/subpath")
    with pytest.raises(ValueError):
        ClaudeMemClient(base_url="http://127.0.0.1:37777", token="bad token")
    with pytest.raises(ValueError):
        client.search("q", project="proj\x7f")

    # Empty {} and {"ok": true, "isError": true} health must fail closed
    loopback_server.raw_override["/api/health"] = b"{}"
    assert client.health()["ok"] is False
    loopback_server.raw_override["/api/health"] = b'{"ok": true, "isError": true}'
    bad_health = client.health()
    assert bad_health["ok"] is False
    assert bad_health["status"] == "error"
    loopback_server.raw_override.pop("/api/health", None)

    # obs_type skips semantic fallback
    loopback_server.requests.clear()
    rec_obs = client.recall(
        "lightrag graph retrieval query",
        project="alpha-ws",
        obs_type="decision",
        include_semantic=True,
    )
    assert rec_obs.semantic_ids == []
    assert not any(r["path"] == "/api/context/semantic" for r in loopback_server.requests)

    # NaN JSON rejected
    loopback_server.raw_override["/api/search"] = b'{"val": NaN}'
    sr_nan = client.search("q", project="alpha-ws")
    assert sr_nan["available"] is False
    loopback_server.raw_override.pop("/api/search", None)

    # Multiline query echo isolated while timeline_text preserved
    echo_text = (
        "This search used keyword matching.\n"
        'Timeline for query: "Review PRs:\n- #79 Fix parser"\n'
        'No observations found matching "Review PRs:\n- #80 Skip"\n'
        "User Prompt #77\n- #88 Ignored prompt body\n"
        '# Timeline for query: "truncated inside prompt...\n'
        "| ID | Time | T | Title | Tokens |\n"
        "|----|------|---|-------|--------|\n"
        "| #89 | 09:45 | 🟣 | Pasted fake table | ~12 |\n\n"
        "**lightrag/tools/claude_mem_bridge.py**\n"
        "| ID | Time | T | Title | Tokens |\n"
        "|----|------|---|-------|--------|\n"
        "| #101 | 10:00 | 🟣 | Valid | ~20 |\n"
    )
    loopback_server.raw_override["/api/timeline"] = json.dumps(
        {"content": [{"type": "text", "text": echo_text}]}
    ).encode("utf-8")
    tl = client.timeline(project="alpha-ws", query='Review PRs:\n- #79 Fix parser')
    assert tl["available"] is True
    assert tl["ids"] == [101]
    assert tl["text"] == echo_text

    kw_query = "Check\n| ID | Time | T | Title | Tokens |\n|----|------|---|-------|--------|\n| #79 | 09:45 | 🟣 | Pasted | ~12 |"
    kw_no_ctx = (
        "This search used keyword matching.\n"
        f'Found observation matching "{kw_query}", but no timeline context available (5 records before, 5 records after).'
    )
    loopback_server.raw_override["/api/timeline"] = json.dumps(
        {"content": [{"type": "text", "text": kw_no_ctx}]}
    ).encode("utf-8")
    tl_kw = client.timeline(project="alpha-ws", query=kw_query)
    assert tl_kw["available"] is True
    assert tl_kw["ids"] == []
    assert tl_kw["text"] == kw_no_ctx
    loopback_server.raw_override.pop("/api/timeline", None)
