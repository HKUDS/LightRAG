"""Drive the Milvus kwargs demo's ``main`` against a stub LightRAG."""

import inspect
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from lightrag.kg import STORAGE_ENV_REQUIREMENTS
from lightrag.llm.openai import (
    gpt_4o_mini_complete,
    openai_complete_if_cache,
    openai_embed,
)
from tests.examples._demo_source import load_demo_definition

pytestmark = pytest.mark.offline


async def test_demo_constructs_and_reads_index_config(capsys):
    environ = {}
    constructed = {}
    index_config = SimpleNamespace(
        index_type="HNSW-from-stub", hnsw_m=7, hnsw_ef_construction=11, hnsw_ef=13
    )
    # Only the attributes LightRAG really has: a lookup of anything else, such
    # as a ``vector_db_storages`` mapping, raises AttributeError.
    rag = SimpleNamespace(
        entities_vdb=SimpleNamespace(index_config=index_config),
        initialize_storages=AsyncMock(),
        ainsert=AsyncMock(),
        aquery=AsyncMock(return_value="answer"),
        finalize_storages=AsyncMock(),
    )

    def fake_lightrag(**kwargs):
        storage = kwargs["vector_storage"]
        # Same check LightRAG.__post_init__ runs through check_storage_env_vars.
        missing = [v for v in STORAGE_ENV_REQUIREMENTS[storage] if v not in environ]
        assert missing == []
        constructed.update(kwargs)
        return rag

    main = load_demo_definition(
        "milvus_kwargs_configuration_demo.py",
        "main",
        {
            "os": SimpleNamespace(environ=environ),
            "LightRAG": fake_lightrag,
            "QueryParam": SimpleNamespace,
            "gpt_4o_mini_complete": gpt_4o_mini_complete,
            "openai_complete_if_cache": openai_complete_if_cache,
            "openai_embed": openai_embed,
        },
    )

    await main()

    # LightRAG calls the LLM function as func(prompt, system_prompt=..., ...);
    # a provider function whose first parameter is the model fails to bind.
    inspect.signature(constructed["llm_model_func"]).bind(
        "user prompt", system_prompt="system prompt", history_messages=[]
    )
    out = capsys.readouterr().out
    assert "Index Type: HNSW-from-stub" in out
    assert "HNSW EF Construction: 11" in out
    rag.finalize_storages.assert_awaited_once()
