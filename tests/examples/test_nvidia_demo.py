"""Load the NVIDIA demo and drive its LLM and embedding functions with stubbed bindings."""

import runpy
import sys
from types import SimpleNamespace

import pytest

import lightrag.llm.nvidia_openai as nvidia_openai
import lightrag.llm.openai as lightrag_openai
from tests.examples._demo_source import EXAMPLES_DIR


@pytest.mark.offline
async def test_demo_imports_and_forwards_to_the_nvidia_bindings(monkeypatch, tmp_path):
    llm_calls = []
    embed_calls = []

    async def fake_complete(model, prompt, **kwargs):
        llm_calls.append((model, prompt, kwargs))
        return '{"high_level_keywords": []}'

    async def fake_embed(texts, **kwargs):
        embed_calls.append((texts, kwargs))
        return [[0.0]]

    monkeypatch.setattr(lightrag_openai, "openai_complete_if_cache", fake_complete)
    monkeypatch.setattr(nvidia_openai, "nvidia_openai_embed", fake_embed)
    monkeypatch.setitem(
        sys.modules, "nest_asyncio", SimpleNamespace(apply=lambda: None)
    )
    monkeypatch.chdir(tmp_path)

    demo = runpy.run_path(
        str(EXAMPLES_DIR / "unofficial-sample" / "lightrag_nvidia_demo.py"),
        run_name="demo",
    )

    result = await demo["llm_model_func"](
        "hello", system_prompt="be brief", keyword_extraction=True, stream=False
    )
    await demo["indexing_embedding_func"](["passage text"])
    await demo["query_embedding_func"](["query text"])

    assert result == '{"high_level_keywords": []}'
    model, prompt, kwargs = llm_calls[0]
    assert (model, prompt) == ("nvidia/llama-3.1-nemotron-70b-instruct", "hello")
    assert kwargs["system_prompt"] == "be brief"
    assert kwargs["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert kwargs["stream"] is False
    assert "keyword_extraction" not in kwargs
    assert [kwargs["input_type"] for _, kwargs in embed_calls] == [
        "passage",
        "query",
    ]
