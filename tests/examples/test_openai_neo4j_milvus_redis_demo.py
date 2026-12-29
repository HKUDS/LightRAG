"""Run the Neo4j/Milvus/Redis demo end to end with LightRAG and Ollama stubbed."""

import asyncio
import os
import runpy
import shutil
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

import lightrag
from lightrag.kg import verify_storage_implementation
from tests.examples._demo_source import EXAMPLES_DIR

DEMO = "lightrag_openai_neo4j_milvus_redis_demo.py"


# test_openai_demo_cleanup.py is the closest existing test, but it loads only a
# demo's main(). This demo also broke in its imports, its storage names, its
# embedding function and its __main__ block, so the whole script has to run.
@pytest.mark.offline
def test_demo_runs_on_one_event_loop_with_valid_storages(monkeypatch, tmp_path):
    ollama = pytest.importorskip("ollama")
    pytest.importorskip("openai")
    calls = []

    class FakeLightRAG:
        def __init__(self, **kwargs):
            self.embedding_func = kwargs["embedding_func"]
            for storage_type in ("kv", "graph", "vector", "doc_status"):
                verify_storage_implementation(
                    f"{storage_type}_storage".upper(),
                    kwargs[f"{storage_type}_storage"],
                )

        def _record(self, name):
            calls.append((name, asyncio.get_running_loop()))

        async def initialize_storages(self):
            self._record("initialize")

        async def ainsert(self, text):
            self._record("insert")
            assert (await self.embedding_func([text])).shape == (1, 768)

        async def aquery(self, query, param):
            self._record(param.mode)

        async def finalize_storages(self):
            self._record("finalize")

    client = SimpleNamespace(
        embed=AsyncMock(return_value={"embeddings": np.ones((1, 768)).tolist()}),
        _client=SimpleNamespace(aclose=AsyncMock()),
    )
    monkeypatch.setattr(ollama, "AsyncClient", lambda **kwargs: client)
    monkeypatch.setattr(lightrag, "LightRAG", FakeLightRAG)
    # The demo creates its working directory next to itself, so run a copy.
    script = shutil.copy(EXAMPLES_DIR / "unofficial-sample" / DEMO, tmp_path)
    (tmp_path / "book.txt").write_text("A short story.", encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    with patch.dict(os.environ):
        runpy.run_path(str(script), run_name="__main__")

    assert [name for name, _ in calls] == [
        "initialize",
        "insert",
        "naive",
        "local",
        "global",
        "hybrid",
        "finalize",
    ]
    # The storage clients belong to the loop that initialized them.
    assert len({id(loop) for _, loop in calls}) == 1
