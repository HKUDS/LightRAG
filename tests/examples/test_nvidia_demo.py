"""Load the NVIDIA demo and drive its LLM and embedding functions with stubbed bindings."""

import runpy
import sys
from types import SimpleNamespace

import pytest

import lightrag
import lightrag.llm.nvidia_openai as nvidia_openai
import lightrag.llm.openai as lightrag_openai
from tests.examples._demo_source import EXAMPLES_DIR

# nvidia/nv-embedqa-e5-v5, the demo's model, returns 1024-dimensional vectors.
EMBEDDING_DIM = 1024


@pytest.mark.offline
async def test_demo_imports_and_forwards_to_the_nvidia_bindings(monkeypatch, tmp_path):
    llm_calls = []
    input_types = []

    async def fake_complete(model, prompt, **kwargs):
        llm_calls.append((model, prompt, kwargs))
        return '{"high_level_keywords": []}'

    class FakeEmbeddingClient:
        def __init__(self, **kwargs):
            self.embeddings = SimpleNamespace(create=self.create)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc_info):
            return None

        async def create(self, *, input, extra_body, **kwargs):
            input_types.append(extra_body["input_type"])
            return SimpleNamespace(
                data=[
                    SimpleNamespace(index=i, embedding=[0.1] * EMBEDDING_DIM)
                    for i in range(len(input))
                ],
                usage=None,
            )

    class FakeLightRAG:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        async def initialize_storages(self):
            return None

    monkeypatch.setattr(lightrag_openai, "openai_complete_if_cache", fake_complete)
    monkeypatch.setattr(nvidia_openai, "AsyncOpenAI", FakeEmbeddingClient)
    monkeypatch.setattr(lightrag, "LightRAG", FakeLightRAG)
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
    # The EmbeddingFunc the demo registers with LightRAG, as LightRAG calls it.
    embedding_func = (await demo["initialize_rag"]()).kwargs["embedding_func"]
    input_types.clear()
    await embedding_func(["passage text"], context="document")
    await embedding_func(["query text"], context="query")

    assert result == '{"high_level_keywords": []}'
    model, prompt, kwargs = llm_calls[0]
    assert (model, prompt) == ("nvidia/llama-3.1-nemotron-70b-instruct", "hello")
    assert kwargs["system_prompt"] == "be brief"
    assert kwargs["base_url"] == "https://integrate.api.nvidia.com/v1"
    assert kwargs["stream"] is False
    assert "keyword_extraction" not in kwargs
    assert embedding_func.embedding_dim == EMBEDDING_DIM
    assert input_types == ["passage", "query"]
