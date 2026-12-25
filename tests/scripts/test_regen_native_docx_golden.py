"""Regression tests for scripts/regen_native_docx_golden.py."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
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


def _load_script():
    spec = importlib.util.spec_from_file_location("regen_native_docx_golden", _SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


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
    """Load the script, pin PROJECT_ROOT, and select one scenario."""
    mod = _load_script()
    monkeypatch.setattr(mod, "PROJECT_ROOT", tmp_path)

    fake_fixtures = ModuleType("_native_docx_fixtures")
    fake_fixtures.SCENARIOS = [_scenario()]
    monkeypatch.setitem(sys.modules, "_native_docx_fixtures", fake_fixtures)

    scenario_dir = tmp_path / _GOLDEN_REL / _SCENARIO_NAME
    return mod, scenario_dir


def _seed_golden(scenario_dir):
    scenario_dir.mkdir(parents=True)
    baseline = scenario_dir / "paper.blocks.jsonl"
    baseline.write_bytes(_OLD_PAYLOAD)
    (scenario_dir / "obsolete.jsonl").write_bytes(_OBSOLETE_PAYLOAD)
    return baseline


def _stub_parser(payload):
    from lightrag.constants import PARSED_DIR_NAME

    class _StubParser:
        async def parse(self, _ctx):
            produced_dir = (
                Path(os.environ["INPUT_DIR"]) / PARSED_DIR_NAME / f"{_FILE_PATH}.parsed"
            )
            produced_dir.mkdir(parents=True, exist_ok=True)
            (produced_dir / "paper.blocks.jsonl").write_bytes(payload)
            (produced_dir / "paper.meta.json").write_bytes(_META_PAYLOAD)

    return _StubParser()


class _FailingParser:
    async def parse(self, _ctx):
        raise RuntimeError("parse failed")


def _use_parser(monkeypatch, parser):
    monkeypatch.setattr("lightrag.parser.registry.get_parser", lambda _engine: parser)


def test_parse_failure_keeps_existing_golden(tmp_path, monkeypatch):
    """A parser error leaves the committed fixture directory untouched."""
    mod, scenario_dir = _setup(tmp_path, monkeypatch)
    baseline = _seed_golden(scenario_dir)
    _use_parser(monkeypatch, _FailingParser())

    with pytest.raises(RuntimeError, match="parse failed"):
        asyncio.run(mod._regen())

    assert baseline.read_bytes() == _OLD_PAYLOAD
    assert (scenario_dir / "obsolete.jsonl").read_bytes() == _OBSOLETE_PAYLOAD


def test_successful_replace_removes_old_files(tmp_path, monkeypatch):
    """A successful run replaces existing fixtures and removes stale files."""
    mod, scenario_dir = _setup(tmp_path, monkeypatch)
    _seed_golden(scenario_dir)
    _use_parser(monkeypatch, _stub_parser(_NEW_PAYLOAD))

    asyncio.run(mod._regen())

    assert (scenario_dir / "paper.blocks.jsonl").read_bytes() == _NEW_PAYLOAD
    assert (scenario_dir / "paper.meta.json").read_bytes() == _META_PAYLOAD
    assert not (scenario_dir / "obsolete.jsonl").exists()
