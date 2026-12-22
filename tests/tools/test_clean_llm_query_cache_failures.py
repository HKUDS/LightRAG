"""A cleanup that failed, or could not be verified, must not look successful.

The final recount is the operator's only evidence that the rows are gone. When it
fails, the report has to say the remaining count is unknown, not zero, and every
failure has to reach the exit status, as in the other tools.
"""

import json

import pytest

from lightrag.kg.json_kv_impl import JsonKVStorage
from lightrag.tools import clean_llm_query_cache as tool_module
from lightrag.tools.clean_llm_query_cache import CleanupTool

pytestmark = pytest.mark.offline

CLEAN_ALL = ["1", "yes", "1", "y"]
ALL_ROWS = ["mix:query:a", "mix:keywords:b", "default:extract:c"]


@pytest.fixture
def cache_file(tmp_path, monkeypatch):
    monkeypatch.setenv("WORKING_DIR", str(tmp_path))
    monkeypatch.delenv("WORKSPACE", raising=False)
    path = tmp_path / "kv_store_llm_response_cache.json"
    path.write_text(
        json.dumps(
            {
                "mix:query:a": {"return": "answer", "cache_type": "query"},
                "mix:keywords:b": {"return": "words", "cache_type": "keywords"},
                "default:extract:c": {"return": "kept", "cache_type": "extract"},
            }
        )
    )
    return path


def run_tool(monkeypatch, answers) -> int:
    """Run the CLI with these answers and return its exit status."""
    replies = iter(answers)
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(replies))
    try:
        tool_module.main()
    except SystemExit as exc:
        return exc.code
    return 0


def break_from_call(monkeypatch, owner, method: str, first_failing_call: int) -> list:
    """Make ``owner.method`` fail from the given call on; returns the calls that failed."""
    original = getattr(owner, method)
    calls = 0
    failed = []

    async def flaky(self, *args):
        nonlocal calls
        calls += 1
        if calls >= first_failing_call:
            failed.append(calls)
            raise ConnectionError("connection lost")
        return await original(self, *args)

    monkeypatch.setattr(owner, method, flaky)
    return failed


def test_failed_verification_leaves_the_remaining_count_unknown(
    cache_file, monkeypatch, capsys
):
    failed = break_from_call(monkeypatch, CleanupTool, "count_query_caches", 2)

    assert run_tool(monkeypatch, CLEAN_ALL) == 1

    assert failed == [2]
    out = capsys.readouterr().out
    assert "Successfully deleted:     2" in out
    assert "Total caches after:       unknown" in out
    assert "After Cleanup" not in out
    assert "SUCCESS" not in out


@pytest.mark.parametrize(
    "owner, method",
    [
        (CleanupTool, "initialize_storage"),
        (CleanupTool, "count_query_caches"),
        (JsonKVStorage, "delete_by_cache_types"),
        (JsonKVStorage, "index_done_callback"),
    ],
)
def test_a_failed_step_exits_with_one(cache_file, monkeypatch, capsys, owner, method):
    failed = break_from_call(monkeypatch, owner, method, 1)

    assert run_tool(monkeypatch, CLEAN_ALL) == 1

    assert failed
    assert "SUCCESS" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "answers, rows_left",
    [
        pytest.param(CLEAN_ALL, ["default:extract:c"], id="cleaned"),
        pytest.param([""], ALL_ROWS, id="no-storage-chosen"),
        pytest.param(["1", "no"], ALL_ROWS, id="server-still-running"),
        pytest.param(["1", "yes", "0"], ALL_ROWS, id="cancelled"),
    ],
)
def test_a_cleaned_or_cancelled_run_exits_with_zero(
    cache_file, monkeypatch, answers, rows_left
):
    assert run_tool(monkeypatch, answers) == 0
    assert list(json.loads(cache_file.read_text())) == rows_left
