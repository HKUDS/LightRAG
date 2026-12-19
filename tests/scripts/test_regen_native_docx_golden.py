"""Regression tests for scripts/regen_native_docx_golden.py.

The existing ``tests/parser/docx/test_native_docx_golden.py`` pins the committed
fixture bytes against the production parse path and never drives ``_regen``, so
regeneration-failure cases need their own tests here.
"""

from __future__ import annotations

import asyncio
import contextlib
import errno
import importlib.util
import shutil
import sys
import tempfile
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

pytestmark = pytest.mark.offline

_SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "regen_native_docx_golden.py"
)
_GOLDEN_REL = Path("tests") / "parser" / "docx" / "golden" / "native_docx"
_SCENARIO_NAME = "text_only_hierarchy"
_FILE_PATH = "paper.docx"
_OLD_PAYLOAD = b'{"uuid":"old"}\n'
_NEW_PAYLOAD = b'{"uuid":"new"}\n'
_OBSOLETE_PAYLOAD = b'{"obsolete":true}\n'
_META_PAYLOAD = b'{"new":true}\n'
_OTHER_PAYLOAD = b'{"other":true}\n'


def _load_script():
    spec = importlib.util.spec_from_file_location("regen_native_docx_golden", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextlib.contextmanager
def _fixed_tempdir(root):
    root.mkdir(parents=True, exist_ok=True)
    yield str(root)


def _scenario():
    return SimpleNamespace(
        name=_SCENARIO_NAME,
        file_path=_FILE_PATH,
        doc_id="doc-1",
        blocks=[{"uuid": "h1"}],
        assets={},
        parse_metadata={},
    )


def _setup(tmp_path, monkeypatch):
    """Load the script, pin PROJECT_ROOT, and select one scenario explicitly."""
    mod = _load_script()
    monkeypatch.setattr(mod, "PROJECT_ROOT", tmp_path)

    fake_fixtures = ModuleType("_native_docx_fixtures")
    fake_fixtures.SCENARIOS = [_scenario()]
    monkeypatch.setitem(sys.modules, "_native_docx_fixtures", fake_fixtures)

    work_root = tmp_path / "_regen_work"
    fake_tempfile = ModuleType("tempfile")
    fake_tempfile.TemporaryDirectory = lambda **_kw: _fixed_tempdir(work_root)
    fake_tempfile.mkdtemp = tempfile.mkdtemp
    monkeypatch.setattr(mod, "tempfile", fake_tempfile)
    fake_shutil = ModuleType("shutil")
    fake_shutil.copyfile = shutil.copyfile
    fake_shutil.move = shutil.move
    fake_shutil.rmtree = shutil.rmtree
    monkeypatch.setattr(mod, "shutil", fake_shutil)

    fixtures_root = tmp_path / _GOLDEN_REL
    scenario_dir = fixtures_root / _SCENARIO_NAME
    return mod, work_root, fixtures_root, scenario_dir


def _seed_golden(scenario_dir):
    scenario_dir.mkdir(parents=True)
    baseline = scenario_dir / "paper.blocks.jsonl"
    baseline.write_bytes(_OLD_PAYLOAD)
    (scenario_dir / "obsolete.jsonl").write_bytes(_OBSOLETE_PAYLOAD)
    return baseline


def _stub_parser(work_root, payload):
    """A parser that writes produced artifacts without driving the real pipeline."""
    from lightrag.constants import PARSED_DIR_NAME

    class _StubParser:
        async def parse(self, _ctx):
            produced_dir = (
                work_root / "inputs" / PARSED_DIR_NAME / f"{_FILE_PATH}.parsed"
            )
            produced_dir.mkdir(parents=True, exist_ok=True)
            (produced_dir / "paper.blocks.jsonl").write_bytes(payload)
            if payload:
                (produced_dir / "paper.meta.json").write_bytes(_META_PAYLOAD)

    return _StubParser()


class _FailingParser:
    async def parse(self, _ctx):
        raise RuntimeError("parse failed")


def _use_parser(monkeypatch, parser):
    monkeypatch.setattr("lightrag.parser.registry.get_parser", lambda _engine: parser)


def _staging_leftovers(fixtures_root):
    return list(fixtures_root.glob(".regen_stage_*"))


def _failing_rename(
    monkeypatch, mod, scenario_dir, also_fail_restore=False, occupy_target=False
):
    """Fail the final staged -> scenario rename (and optionally the restore).

    ``occupy_target`` models another process creating a non-empty directory at
    the target after the backup, so the real rename fails (EEXIST/ENOTEMPTY).
    Returns a dict recording the errno of that real conflict.
    """
    original = Path.rename
    observed = {}

    def wrapper(self, target):
        target = Path(target)
        if self.name == "golden" and target == scenario_dir:
            if occupy_target:
                target.mkdir()
                (target / "other.jsonl").write_bytes(_OTHER_PAYLOAD)
                try:
                    return original(self, target)
                except OSError as conflict:
                    observed["errno"] = conflict.errno
                    raise
            raise OSError(errno.ENOSPC, "No space left on device")
        if also_fail_restore and self.name == "backup" and target == scenario_dir:
            raise OSError(errno.EIO, "restore failed")
        return original(self, target)

    monkeypatch.setattr(mod.Path, "rename", wrapper)
    return observed


def _assert_original_error(exc, expected_errno=errno.ENOSPC):
    assert exc.value.errno == expected_errno  # original exception preserved


def _assert_recoverable_backup(fixtures_root, scenario_dir, occupied=False):
    """The only old copy survives for manual recovery."""
    leftovers = _staging_leftovers(fixtures_root)
    assert len(leftovers) == 1
    backup = leftovers[0] / "backup"
    assert (backup / "paper.blocks.jsonl").read_bytes() == _OLD_PAYLOAD
    assert (backup / "obsolete.jsonl").read_bytes() == _OBSOLETE_PAYLOAD
    if occupied:
        # Both old (backup) and new (occupying directory) content survive.
        assert (scenario_dir / "other.jsonl").read_bytes() == _OTHER_PAYLOAD
        assert not (scenario_dir / "paper.blocks.jsonl").exists()
    else:
        assert not scenario_dir.exists()


def test_parse_failure_keeps_existing_golden(tmp_path, monkeypatch):
    """A parse exception must not clear the committed baseline.

    ``tests/parser/docx/test_native_docx_golden.py`` only pins fixture bytes
    against the production parse path, so it cannot take this case.
    """
    mod, _work, fixtures_root, scenario_dir = _setup(tmp_path, monkeypatch)
    baseline = _seed_golden(scenario_dir)
    _use_parser(monkeypatch, _FailingParser())

    with pytest.raises(RuntimeError, match="parse failed"):
        asyncio.run(mod._regen())

    assert baseline.read_bytes() == _OLD_PAYLOAD
    assert (scenario_dir / "obsolete.jsonl").read_bytes() == _OBSOLETE_PAYLOAD
    assert _staging_leftovers(fixtures_root) == []


def test_empty_artifacts_keep_existing_golden(tmp_path, monkeypatch):
    """Empty produced artifacts fail before the committed directory is touched."""
    mod, work_root, fixtures_root, scenario_dir = _setup(tmp_path, monkeypatch)
    baseline = _seed_golden(scenario_dir)
    _use_parser(monkeypatch, _stub_parser(work_root, b""))

    with pytest.raises(RuntimeError, match="non-empty"):
        asyncio.run(mod._regen())

    assert baseline.read_bytes() == _OLD_PAYLOAD
    assert _staging_leftovers(fixtures_root) == []


def test_staging_copy_failure_keeps_existing_golden(tmp_path, monkeypatch):
    """A copy failure while staging leaves the committed fixtures untouched."""
    mod, work_root, fixtures_root, scenario_dir = _setup(tmp_path, monkeypatch)
    baseline = _seed_golden(scenario_dir)
    _use_parser(monkeypatch, _stub_parser(work_root, _NEW_PAYLOAD))

    def _failing_copyfile(_src, _dst):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(mod.shutil, "copyfile", _failing_copyfile)

    with pytest.raises(OSError) as exc:
        asyncio.run(mod._regen())

    _assert_original_error(exc)
    assert baseline.read_bytes() == _OLD_PAYLOAD
    assert (scenario_dir / "obsolete.jsonl").exists()
    assert _staging_leftovers(fixtures_root) == []


def test_replace_failure_restores_existing_golden(tmp_path, monkeypatch):
    """A failed final rename restores the backup and re-raises the original error."""
    mod, work_root, fixtures_root, scenario_dir = _setup(tmp_path, monkeypatch)
    baseline = _seed_golden(scenario_dir)
    _use_parser(monkeypatch, _stub_parser(work_root, _NEW_PAYLOAD))
    _failing_rename(monkeypatch, mod, scenario_dir)

    with pytest.raises(OSError) as exc:
        asyncio.run(mod._regen())

    _assert_original_error(exc)
    assert baseline.read_bytes() == _OLD_PAYLOAD
    assert (scenario_dir / "obsolete.jsonl").read_bytes() == _OBSOLETE_PAYLOAD
    assert not (scenario_dir / "paper.meta.json").exists()
    assert _staging_leftovers(fixtures_root) == []


@pytest.mark.parametrize(
    ("also_fail_restore", "occupy_target"),
    [
        pytest.param(True, False, id="restore-rename-fails"),
        pytest.param(False, True, id="target-occupied"),
    ],
)
def test_recovery_failure_keeps_backup(
    tmp_path, monkeypatch, also_fail_restore, occupy_target, capsys
):
    """When the restore also fails, the only backup is not cleaned up.

    The target-occupied case models a conflict after the backup: the new
    directory must not be overwritten and the original copies survive.
    """
    mod, work_root, fixtures_root, scenario_dir = _setup(tmp_path, monkeypatch)
    _seed_golden(scenario_dir)
    _use_parser(monkeypatch, _stub_parser(work_root, _NEW_PAYLOAD))
    observed = _failing_rename(
        monkeypatch,
        mod,
        scenario_dir,
        also_fail_restore=also_fail_restore,
        occupy_target=occupy_target,
    )

    with pytest.raises(OSError) as exc:
        asyncio.run(mod._regen())

    _assert_original_error(exc, observed.get("errno", errno.ENOSPC))
    _assert_recoverable_backup(fixtures_root, scenario_dir, occupied=occupy_target)
    assert (
        str(_staging_leftovers(fixtures_root)[0] / "backup") in capsys.readouterr().err
    )


def test_successful_replace_removes_old_files(tmp_path, monkeypatch):
    """A successful swap installs the new files and cleans up the old ones."""
    mod, work_root, fixtures_root, scenario_dir = _setup(tmp_path, monkeypatch)
    _seed_golden(scenario_dir)
    _use_parser(monkeypatch, _stub_parser(work_root, _NEW_PAYLOAD))

    asyncio.run(mod._regen())

    assert (scenario_dir / "paper.blocks.jsonl").read_bytes() == _NEW_PAYLOAD
    assert (scenario_dir / "paper.meta.json").read_bytes() == _META_PAYLOAD
    assert not (scenario_dir / "obsolete.jsonl").exists()
    assert _staging_leftovers(fixtures_root) == []
