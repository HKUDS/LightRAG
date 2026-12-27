"""Exercise demo initialization and cleanup without calling providers.

The SDK quickstart in ``docs/ProgramingWithCore.md`` is covered too: it is the
sample users copy first, and it has the same cleanup shape.
"""

import inspect
import os
import runpy
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from tests.examples._demo_source import (
    EXAMPLES_DIR,
    load_demo_definition,
    load_source_definition,
)

pytestmark = pytest.mark.offline

DEMOS = [
    "lightrag_openai_demo.py",
    "lightrag_openai_compatible_demo.py",
    "lightrag_ollama_demo.py",
    "unofficial-sample/lightrag_cloudflare_demo.py",
]


@pytest.mark.parametrize("model", [None, "custom-model"])
async def test_openai_demo_forwards_selected_model(model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    if model is None:
        monkeypatch.delenv("LLM_MODEL", raising=False)
    else:
        monkeypatch.setenv("LLM_MODEL", model)
    constructor = Mock(return_value=AsyncMock())
    complete = AsyncMock()
    monkeypatch.setattr("lightrag.LightRAG", constructor)
    monkeypatch.setattr("lightrag.llm.openai.openai_complete_if_cache", complete)
    demo = runpy.run_path(str(EXAMPLES_DIR / "lightrag_openai_demo.py"))

    await demo["initialize_rag"]()
    config = constructor.call_args.kwargs
    await config["llm_model_func"]("test", hashing_kv=Mock(global_config=config))
    assert complete.await_args.args[0] == (model or "gpt-6-luna")


def _load_main(demo, working_dir, initialize_rag):
    return load_demo_definition(
        demo,
        "main",
        {
            "os": os,
            "inspect": inspect,
            "WORKING_DIR": str(working_dir),
            "initialize_rag": initialize_rag,
            "QueryParam": Mock(),
        },
    )


@pytest.mark.parametrize("demo", DEMOS)
async def test_initialization_failure_does_not_mask_diagnostic(
    demo, tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    main = _load_main(
        demo,
        tmp_path,
        AsyncMock(side_effect=RuntimeError("storage unavailable")),
    )

    # Without ``rag = None`` before the ``try``, ``finally`` reads the
    # unassigned local and raises UnboundLocalError over the handled failure.
    await main()

    assert "storage unavailable" in capsys.readouterr().out


@pytest.mark.parametrize("demo", DEMOS)
async def test_initialized_rag_is_finalized(demo, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    (tmp_path / "book.txt").write_text("A short offline book.", encoding="utf-8")
    rag = Mock(
        embedding_func=AsyncMock(return_value=np.zeros((1, 2))),
        ainsert=AsyncMock(),
        aquery=AsyncMock(return_value="answer"),
        finalize_storages=AsyncMock(),
        llm_response_cache=Mock(index_done_callback=AsyncMock()),
    )
    main = _load_main(demo, tmp_path, AsyncMock(return_value=rag))

    await main()

    assert "An error occurred" not in capsys.readouterr().out
    rag.finalize_storages.assert_awaited_once()


def _load_quickstart_main(lightrag_cls):
    """``main`` of the first Python block under *A Simple Program*."""
    doc = EXAMPLES_DIR.parent / "docs" / "ProgramingWithCore.md"
    text = doc.read_text(encoding="utf-8")
    section = text.split("## A Simple Program", 1)[1]
    source = section.split("```python\n", 1)[1].split("```", 1)[0]
    return load_source_definition(
        source,
        str(doc),
        "main",
        {
            "LightRAG": lightrag_cls,
            "QueryParam": Mock(),
            "WORKING_DIR": "unused",
            "openai_embed": Mock(),
            "gpt_4o_mini_complete": Mock(),
        },
    )


@pytest.mark.parametrize(
    "failing_step, finalize_calls",
    [
        # Nothing was constructed: ``finally`` must not read an unbound local.
        ("construct", 0),
        # A constructed instance is finalized even though startup was refused
        # (docs: "A failed initialize_storages() is final for that instance").
        ("initialize", 1),
    ],
)
async def test_quickstart_startup_failure_keeps_diagnostic_and_finalizes(
    failing_step, finalize_calls, capsys
):
    rag = Mock(
        initialize_storages=AsyncMock(
            side_effect=RuntimeError("storage refused")
            if failing_step == "initialize"
            else None
        ),
        finalize_storages=AsyncMock(),
    )
    lightrag_cls = Mock(
        return_value=rag,
        side_effect=RuntimeError("storage refused")
        if failing_step == "construct"
        else None,
    )
    main = _load_quickstart_main(lightrag_cls)

    await main()

    assert "storage refused" in capsys.readouterr().out
    lightrag_cls.assert_called_once()
    assert rag.finalize_storages.await_count == finalize_calls
