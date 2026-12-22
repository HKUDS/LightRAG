"""Regression tests for the LLM cache migration tool."""

import builtins
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from lightrag.tools.clean_llm_query_cache import CleanupTool
from lightrag.tools.migrate_llm_cache import MigrationTool
from tests.kg.redis_impl.fake_redis import FakeRedis

pytestmark = pytest.mark.offline


class _FakeLock:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeJsonStorage:
    def __init__(self, data):
        self._data = data
        self._storage_lock = _FakeLock()


@pytest.mark.asyncio
async def test_json_migration_includes_multimodal_analysis_caches():
    tool = MigrationTool()
    storage = _FakeJsonStorage(
        {
            "default:extract:extract-hash": {"return": "extract"},
            "default:summary:summary-hash": {"return": "summary"},
            "default:analysis:analysis-hash": {
                "return": '{"name": "diagram"}',
                "cache_type": "analysis",
            },
            "mix:query:query-hash": {"return": "query"},
            "default:unknown:unknown-hash": {"return": "unknown"},
        }
    )

    loaded = await tool.get_default_caches_json(storage)
    counted = await tool.count_default_caches_json(storage)
    streamed = [
        batch async for batch in tool.stream_default_caches_json(storage, batch_size=2)
    ]
    type_counts = await tool.count_cache_types(loaded)

    assert list(loaded) == [
        "default:extract:extract-hash",
        "default:summary:summary-hash",
        "default:analysis:analysis-hash",
    ]
    assert counted == 3
    assert [key for batch in streamed for key in batch] == list(loaded)
    # Every supported default type is reported, present or not (that is what
    # makes an omitted type visible in the operator's count line); a type the
    # tool does not migrate -- the ``default:unknown`` row above -- never is.
    assert type_counts == {
        "extract": 1,
        "summary": 1,
        "analysis": 1,
        "smartheading": 0,
    }


@pytest.mark.parametrize("tool_class", [MigrationTool, CleanupTool])
@pytest.mark.parametrize(
    ("pg_workspace", "expected_workspace"),
    [
        # The server serves WORKSPACE=my-project as "my_project"; the tool
        # must open the same namespace, not an empty one beside it.
        ("", "my_project"),
        # A storage-specific override still wins, as it does in the storage.
        ("pg-space", "pg-space"),
    ],
)
@pytest.mark.asyncio
async def test_setup_storage_opens_the_servers_workspace(
    monkeypatch, tool_class, pg_workspace, expected_workspace
):
    """``CleanupTool`` (lightrag-clean-llmqc) keeps its own copy of the
    migration tool's workspace selection, so both copies are driven here."""
    opened = []

    async def _initialize_storage(_self, storage_name, workspace):
        opened.append((storage_name, workspace))
        raise RuntimeError("stop after the workspace is chosen")

    monkeypatch.setenv("WORKSPACE", "my-project")
    monkeypatch.setenv("POSTGRES_WORKSPACE", pg_workspace)
    monkeypatch.setattr(tool_class, "initialize_storage", _initialize_storage)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "3")  # PGKVStorage

    tool = tool_class()
    setup = (
        tool.setup_storage("Source")
        if tool_class is MigrationTool
        else tool.setup_storage()
    )
    assert (await setup)[0] is None
    assert opened == [("PGKVStorage", expected_workspace)]


@pytest.mark.asyncio
async def test_unreadable_redis_row_is_reported_as_lost(capsys):
    """The readable rows still migrate, but the report must not claim success."""
    redis = FakeRedis()
    redis.store = {
        "ws_cache:default:extract:good": json.dumps({"return": "extract"}),
        "ws_cache:default:extract:truncated": '{"return": "extr',
        "ws_cache:default:summary:good": json.dumps({"return": "summary"}),
    }

    @asynccontextmanager
    async def _connection():
        yield redis

    source = SimpleNamespace(
        final_namespace="ws_cache", _get_redis_connection=_connection
    )
    migrated = {}

    async def _upsert(batch):
        migrated.update(batch)

    async def _index_done_callback():
        pass

    target = SimpleNamespace(upsert=_upsert, index_done_callback=_index_done_callback)

    tool = MigrationTool()
    stats = await tool.migrate_caches_streaming(
        source, "RedisKVStorage", target, "JsonKVStorage", total_records=3
    )
    tool.print_migration_report(stats)
    report = capsys.readouterr().out

    assert migrated == {
        "default:extract:good": {"return": "extract"},
        "default:summary:good": {"return": "summary"},
    }
    assert (stats.successful_records, stats.failed_records) == (2, 1)
    assert "default:extract:truncated: Unterminated string" in report
    assert "Migration completed with errors" in report
    assert "SUCCESS" not in report
