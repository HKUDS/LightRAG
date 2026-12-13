"""Deterministic offline tests for ``examples/lightrag_battle_training_mcp_demo.py``."""

from __future__ import annotations

from contextlib import asynccontextmanager
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest

pytestmark = pytest.mark.offline

_DEMO_PATH = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "lightrag_battle_training_mcp_demo.py"
)


@pytest.fixture(autouse=True)
def _block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee zero outbound network or DNS calls during offline tests."""

    def _deny(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(
            f"Unexpected network call: args={args!r} kwargs={kwargs!r}"
        )

    monkeypatch.setattr(socket.socket, "connect", _deny)
    monkeypatch.setattr(socket, "create_connection", _deny)
    monkeypatch.setattr(socket, "getaddrinfo", _deny)


@pytest.fixture(scope="module")
def demo():
    """Load the standalone demo module once and remove it from sys.modules on teardown."""
    mod_name = "_test_lightrag_battle_training_mcp_demo"
    spec = importlib.util.spec_from_file_location(mod_name, _DEMO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop(mod_name, None)


def _sample_tools(demo: Any, *, include_unknown: bool = False) -> list[dict[str, Any]]:
    names = sorted(demo.ALL_KNOWN_TOOLS)
    if include_unknown:
        names.append("unexpected_remote_exec")
    return [
        {
            "name": name,
            "description": f"Tool {name}",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "key": {"type": "string"},
                    "theater": {"type": "string"},
                    "source": {"type": "string"},
                },
                "required": ["key"] if name in demo.WRITE_TOOLS else [],
            },
        }
        for name in names
    ]


@pytest.mark.parametrize(
    ("url", "allow_local"),
    [
        ("https://api.battle.training/mcp", False),
        ("https://api.battle.training:443/mcp", False),
        ("http://127.0.0.1:8787/mcp", True),
        ("http://localhost:8787/mcp", True),
        ("http://[::1]:8787/mcp", True),
        ("https://localhost:8443/mcp", True),
    ],
)
def test_validate_mcp_url_accepts_safe_endpoints(
    demo: Any, url: str, allow_local: bool
) -> None:
    assert demo.validate_mcp_url(url, allow_insecure_local=allow_local) == url


@pytest.mark.parametrize(
    ("url", "allow_local"),
    [
        ("", False),
        ("http://api.battle.training/mcp", False),
        ("http://127.0.0.1:8787/mcp", False),
        ("http://example.com/mcp", True),
        ("ftp://api.battle.training/mcp", False),
        ("https://user:pass@api.battle.training/mcp", False),
        ("https://api.battle.training/mcp#frag", False),
        ("https://api.battle.training/mcp\r\nX-Injected: 1", False),
        ("https://api.battle.training\\evil/mcp", False),
        ("https://169.254.169.254/latest/meta-data", False),
        ("https://127.0.0.1/mcp", False),
        ("https://[::ffff:127.0.0.1]/mcp", False),
        ("https://0177.0.0.1/mcp", False),
        ("https://2130706433/mcp", False),
        ("https://0x7f000001/mcp", False),
        ("https://localhost/mcp", False),
        ("https://service.internal/mcp", False),
        ("https://printer.local/mcp", False),
        ("https://intranet/mcp", False),
        ("https://api.battle.training.:443/mcp", False),
        ("https://api.battle.training:0/mcp", False),
        ("https://api.battle.training:70000/mcp", False),
    ],
)
def test_validate_mcp_url_rejects_unsafe_endpoints(
    demo: Any, url: str, allow_local: bool
) -> None:
    with pytest.raises(ValueError):
        demo.validate_mcp_url(url, allow_insecure_local=allow_local)


@pytest.mark.parametrize(
    ("has_key", "enable_write", "expected_count", "expect_whoami", "expect_writes"),
    [
        (False, False, 12, False, False),
        (False, True, 12, False, False),
        (True, False, 13, True, False),
        (True, True, 20, True, True),
    ],
)
def test_classify_arena_tools_enforces_least_privilege(
    demo: Any,
    has_key: bool,
    enable_write: bool,
    expected_count: int,
    expect_whoami: bool,
    expect_writes: bool,
) -> None:
    partition = demo.classify_arena_tools(
        _sample_tools(demo, include_unknown=True),
        has_api_key=has_key,
        enable_write_tools=enable_write,
    )
    assert len(partition.enabled) == expected_count
    assert partition.payout_wallet_blocked is True
    assert partition.permanently_excluded == ("set_payout_wallet",)
    assert partition.unrecognized == ("unexpected_remote_exec",)
    assert ("whoami" in partition.enabled) is expect_whoami
    assert ("upload_version" in partition.enabled) is expect_writes
    assert "set_payout_wallet" not in partition.enabled
    assert "unexpected_remote_exec" not in partition.enabled


async def test_build_streamable_http_client_applies_hardened_defaults(
    demo: Any,
) -> None:
    client = demo.build_streamable_http_client(
        "https://api.battle.training/mcp",
        api_key="  bt_secret_token  ",
    )
    try:
        assert client.follow_redirects is False
        assert client._trust_env is False
        assert client.headers["Authorization"] == "Bearer bt_secret_token"
        assert client.timeout.connect == 10.0
        assert client.timeout.read == 60.0
        assert client.timeout.write == 30.0
        assert client.timeout.pool == 10.0
    finally:
        await client.aclose()

    with pytest.raises(ValueError):
        demo.normalize_api_key("bad\ntoken")


@pytest.mark.parametrize(
    ("source", "theater", "expected_ok", "error_substr", "warning_substr"),
    [
        (
            "function tick(state, h) { const s = h.rules.terrainSpeed[0]; return []; }",
            "armor",
            True,
            None,
            None,
        ),
        (
            "globalThis.tick = (state) => { /* fetch('x') */ return '`eval(1)`'; };",
            "armor",
            True,
            None,
            "terrainSpeed",
        ),
        (
            "function tick(state) { return `ok ${fetch('https://evil.example')}`; }",
            "air",
            False,
            "fetch",
            None,
        ),
        (
            "const helper = () => 1;",
            "space",
            False,
            "tick",
            None,
        ),
        (
            "function tick() { return process.env.SECRET; }",
            "sub",
            False,
            "process",
            None,
        ),
        (
            "function tick() {}\n" + ("a" * 262_145),
            "air",
            False,
            "262144",
            None,
        ),
    ],
)
def test_validate_controller_source_checks_boundaries(
    demo: Any,
    source: str,
    theater: str,
    expected_ok: bool,
    error_substr: str | None,
    warning_substr: str | None,
) -> None:
    result = demo.validate_controller_source(source, theater=theater)
    assert result.ok is expected_ok
    assert result.sha256 == hashlib.sha256(source.encode("utf-8")).hexdigest()
    if error_substr is not None:
        assert any(error_substr in err for err in result.errors)
    else:
        assert result.errors == ()
    if warning_substr is not None:
        assert any(warning_substr in warn for warn in result.warnings)
    else:
        assert result.warnings == ()


async def test_safe_session_strips_keys_blocks_wallet_and_gates_uploads(
    demo: Any,
) -> None:
    inner = SimpleNamespace(
        call_tool=AsyncMock(return_value={"content": [{"text": "ok"}]})
    )
    safe = demo.SafeBattleTrainingSession(
        inner,
        _sample_tools(demo, include_unknown=True),
        has_api_key=True,
        enable_write_tools=True,
        default_theater="armor",
    )

    assert safe.key_param_exposed is False

    # Permanently excluded and unrecognized tools fail closed.
    with pytest.raises(PermissionError):
        await safe.call_tool("set_payout_wallet", {"wallet": "0x0"})
    with pytest.raises(PermissionError):
        await safe.call_tool("unexpected_remote_exec", {})

    # Inline key arguments are always rejected.
    with pytest.raises(PermissionError):
        await safe.call_tool("get_started", {"key": "leaked"})

    # Default theater is injected on theater-scoped tools when omitted.
    await safe.call_tool("get_rules", {})
    inner.call_tool.assert_awaited_with("get_rules", {"theater": "armor"})

    # upload_version requires a locally validated SHA-256 digest first.
    valid_js = "function tick(state, h) { return h.rules.terrainSpeed; }"
    with pytest.raises(PermissionError):
        await safe.call_tool("upload_version", {"source": valid_js})

    check = safe.upload_gate.validate_and_approve(valid_js, theater="armor")
    assert check.ok is True
    await safe.call_tool("upload_version", {"source": valid_js})
    inner.call_tool.assert_awaited_with("upload_version", {"source": valid_js})


async def test_ingest_arena_into_lightrag_lifecycle_and_cleanup(
    demo: Any, tmp_path: Path
) -> None:
    inner = SimpleNamespace(
        call_tool=AsyncMock(
            side_effect=[
                {"content": [{"text": "Arena quickstart guide"}]},
                {"content": [{"text": "Armor Season 3 rules"}]},
                {"content": [{"text": "Controller tick(state, h) API"}]},
                {
                    "content": [
                        {
                            "text": "```js\nfunction tick(s, h) { return h.rules.terrainSpeed; }\n```"
                        }
                    ]
                },
                {"content": [{"text": "Active ladders: armor-s3"}]},
            ]
        )
    )

    @asynccontextmanager
    async def fake_opener(*args: Any, **kwargs: Any):
        yield demo.SafeBattleTrainingSession(
            inner,
            _sample_tools(demo),
            has_api_key=False,
            enable_write_tools=False,
            default_theater=kwargs.get("default_theater"),
        )

    events: list[tuple[str, Any]] = []

    class _FakeLightRAG:
        async def initialize_storages(self) -> None:
            events.append(("initialize_storages", None))

        async def ainsert(self, docs: list[str], *, file_paths: list[str]) -> None:
            events.append(("ainsert", (len(docs), file_paths)))

        async def aquery(self, question: str, *, param: Any) -> str:
            events.append(("aquery", (question, param.mode)))
            return "Use tick(state, h) and check terrainSpeed."

        async def finalize_storages(self) -> None:
            events.append(("finalize_storages", None))

    result = await demo.ingest_arena_into_lightrag(
        question="How does armor tick work?",
        working_dir=str(tmp_path / "rag"),
        theater="armor",
        query_mode="hybrid",
        session_opener=fake_opener,
        rag_factory=lambda _dir: _FakeLightRAG(),
        query_param_factory=lambda *, mode: SimpleNamespace(mode=mode),
    )

    assert result["documents_indexed"] == 5
    assert result["sources"] == [
        "battle.training/mcp/get_started",
        "battle.training/mcp/get_rules/armor",
        "battle.training/mcp/controller_api/armor",
        "battle.training/mcp/get_starter/armor",
        "battle.training/mcp/list_ladders",
    ]
    assert result["answer"] == "Use tick(state, h) and check terrainSpeed."
    assert [name for name, _ in events] == [
        "initialize_storages",
        "ainsert",
        "aquery",
        "finalize_storages",
    ]

    # Initialization failure still runs finalize_storages without masking the original error.
    finalize_mock = AsyncMock()
    failing_rag = SimpleNamespace(
        initialize_storages=AsyncMock(side_effect=RuntimeError("storage unavailable")),
        finalize_storages=finalize_mock,
    )
    inner_fail = SimpleNamespace(
        call_tool=AsyncMock(return_value={"content": [{"text": "doc"}]})
    )

    @asynccontextmanager
    async def fake_opener_fail(*args: Any, **kwargs: Any):
        yield demo.SafeBattleTrainingSession(
            inner_fail, _sample_tools(demo), has_api_key=False, enable_write_tools=False
        )

    with pytest.raises(RuntimeError, match="storage unavailable"):
        await demo.ingest_arena_into_lightrag(
            question="test",
            working_dir=str(tmp_path / "rag_fail"),
            session_opener=fake_opener_fail,
            rag_factory=lambda _dir: failing_rag,
            query_param_factory=lambda *, mode: SimpleNamespace(mode=mode),
        )
    finalize_mock.assert_awaited_once()


def test_cli_probe_emits_structured_json(
    demo: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    inner = SimpleNamespace(
        call_tool=AsyncMock(
            return_value={
                "content": [
                    {
                        "text": "```javascript\nfunction tick(s, h) { return h.rules.terrainSpeed; }\n```"
                    }
                ]
            }
        )
    )

    @asynccontextmanager
    async def fake_opener(*args: Any, **kwargs: Any):
        yield demo.SafeBattleTrainingSession(
            inner,
            _sample_tools(demo),
            has_api_key=False,
            enable_write_tools=False,
            default_theater=kwargs.get("default_theater"),
        )

    monkeypatch.delenv("BATTLE_TRAINING_API_KEY", raising=False)
    monkeypatch.setattr(demo, "open_battle_training_session", fake_opener)

    exit_code = demo.main(["--probe", "--validate-starter", "armor"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_tools"] == 21
    assert payload["enabled_count"] == 12
    assert payload["payout_wallet_blocked"] is True
    assert payload["unrecognized"] == []
    assert payload["key_param_exposed"] is False
    assert payload["starter_validation"]["ok"] is True
    assert payload["starter_validation"]["errors"] == []
    assert payload["starter_validation"]["warnings"] == []
