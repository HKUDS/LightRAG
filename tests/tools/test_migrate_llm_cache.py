"""Regression tests for the LLM cache migration tool."""

import builtins

import pytest

from lightrag.tools.clean_llm_query_cache import CleanupTool
from lightrag.tools.migrate_llm_cache import MigrationTool, MigrationStats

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


# test_setup_storage_opens_the_servers_workspace drives setup_storage's
# workspace choice only; it cannot observe run()/main() exit statuses, so the
# failure, interrupt, cancel and main() cases below are new functions.
def _stub_shared_storage(monkeypatch):
    import lightrag.kg.shared_storage as shared

    monkeypatch.setattr(shared, "initialize_share_data", lambda workers=1: None)
    monkeypatch.setattr(shared, "finalize_share_data", lambda: None)


class _Storage:
    def __init__(self, finalize_error=None, *, workspace="default"):
        self.workspace = workspace
        self._finalize_error = finalize_error

    async def finalize(self):
        if self._finalize_error:
            raise self._finalize_error


def _fake_setup(monkeypatch, *, source=None, target=None, source_count=2):
    async def _setup(_self, storage_type, **_kwargs):
        if storage_type == "Source":
            return source, "JsonKVStorage", "", source_count
        if target is None:
            return None, None, None, 0
        return target, "PGKVStorage", "default", 0

    monkeypatch.setattr(MigrationTool, "setup_storage", _setup)
    monkeypatch.setattr(MigrationTool, "count_available_storage_types", lambda _self: 2)


@pytest.mark.asyncio
async def test_source_initialization_failure_exits_one(monkeypatch, capsys):
    _stub_shared_storage(monkeypatch)

    async def _fail_initialize(_self, _storage_name, _workspace):
        raise RuntimeError("connection refused")

    monkeypatch.setattr(MigrationTool, "initialize_storage", _fail_initialize)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "3")  # PGKVStorage

    assert await MigrationTool().run() == 1
    out = capsys.readouterr().out
    assert "✗ Initialization failed: connection refused" in out
    assert "SUCCESS" not in out


@pytest.mark.asyncio
async def test_counting_failure_exits_one(monkeypatch, capsys):
    _stub_shared_storage(monkeypatch)

    async def _initialize_storage(_self, _storage_name, _workspace):
        return _Storage()

    async def _fail_count(_self, _storage, _storage_name):
        raise RuntimeError("count failed")

    monkeypatch.setattr(MigrationTool, "initialize_storage", _initialize_storage)
    monkeypatch.setattr(MigrationTool, "count_default_caches", _fail_count)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "3")  # PGKVStorage

    assert await MigrationTool().run() == 1
    out = capsys.readouterr().out
    assert "✗ Counting failed: count failed" in out
    assert "SUCCESS" not in out


@pytest.mark.asyncio
async def test_batch_errors_exit_one_after_the_report(monkeypatch, capsys):
    _stub_shared_storage(monkeypatch)
    _fake_setup(monkeypatch, source=_Storage(), target=_Storage())

    async def _migrate(_self, *_args, **_kwargs):
        stats = MigrationStats(total_source_records=2, total_batches=1)
        stats.add_error(1, RuntimeError("write failed"), 2)
        return stats

    monkeypatch.setattr(MigrationTool, "migrate_caches_streaming", _migrate)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "y")

    assert await MigrationTool().run() == 1
    assert "WARNING: Migration completed with errors!" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_user_cancel_exits_zero(monkeypatch, capsys):
    _stub_shared_storage(monkeypatch)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "")

    assert await MigrationTool().run() == 0
    assert "Migration cancelled by user" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_run_resets_failed_from_a_previous_run(monkeypatch):
    _stub_shared_storage(monkeypatch)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "")

    tool = MigrationTool()
    tool.failed = True

    assert await tool.run() == 0
    assert tool.failed is False


@pytest.mark.asyncio
async def test_interrupted_migration_exits_one(monkeypatch, capsys):
    _stub_shared_storage(monkeypatch)

    async def _interrupt(_self, *_args, **_kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(MigrationTool, "setup_storage", _interrupt)

    assert await MigrationTool().run() == 1
    assert "Migration interrupted by user" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_no_configured_target_storage_exits_one(monkeypatch, capsys):
    _stub_shared_storage(monkeypatch)
    _fake_setup(monkeypatch, source=_Storage())
    monkeypatch.setattr(MigrationTool, "count_available_storage_types", lambda _self: 1)

    assert await MigrationTool().run() == 1
    assert "Migration Not Possible" in capsys.readouterr().out


@pytest.mark.asyncio
async def test_target_prompt_cancel_exits_zero(monkeypatch, capsys):
    _stub_shared_storage(monkeypatch)
    _fake_setup(monkeypatch, source=_Storage(), target=None)

    assert await MigrationTool().run() == 0
    assert "Target storage setup failed" not in capsys.readouterr().out


@pytest.mark.asyncio
async def test_finalize_failure_exits_one(monkeypatch, capsys):
    _stub_shared_storage(monkeypatch)
    _fake_setup(
        monkeypatch,
        source=_Storage(),
        target=_Storage(RuntimeError("finalize failed")),
        source_count=1,
    )

    async def _clean(_self, *_args, **_kwargs):
        return MigrationStats(total_source_records=1, total_batches=1)

    monkeypatch.setattr(MigrationTool, "migrate_caches_streaming", _clean)
    monkeypatch.setattr(builtins, "input", lambda _prompt="": "y")

    assert await MigrationTool().run() == 1
    assert "finalize failed" in capsys.readouterr().out


def test_main_raises_system_exit_for_a_failed_run(monkeypatch):
    import lightrag.tools.migrate_llm_cache as migrate

    async def _failed_run(_self):
        return 1

    monkeypatch.setattr(MigrationTool, "run", _failed_run)

    with pytest.raises(SystemExit) as exc:
        migrate.main()

    assert exc.value.code == 1
