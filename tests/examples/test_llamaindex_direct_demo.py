"""Drive the LlamaIndex direct demo's LLM function against a mocked chat-completions endpoint."""

import json
import runpy
import sys
from types import SimpleNamespace

import httpx
import pytest

from tests.examples._demo_source import EXAMPLES_DIR


@pytest.mark.offline
async def test_default_model_reaches_openai_chat_completions(monkeypatch, tmp_path):
    llama_index_openai = pytest.importorskip("llama_index.llms.openai")
    pytest.importorskip("llama_index.embeddings.openai")
    requests = []

    def respond(request):
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-direct-demo",
                "object": "chat.completion",
                "created": 0,
                "model": "gpt-6-luna",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "mocked reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

    real_openai = llama_index_openai.OpenAI
    monkeypatch.setitem(
        sys.modules, "nest_asyncio", SimpleNamespace(apply=lambda: None)
    )
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    monkeypatch.chdir(tmp_path)

    async with httpx.AsyncClient(
        transport=httpx.MockTransport(respond)
    ) as async_client:

        def openai_factory(**kwargs):
            return real_openai(
                **kwargs,
                api_base="https://example.invalid/v1",
                async_http_client=async_client,
            )

        monkeypatch.setattr(llama_index_openai, "OpenAI", openai_factory)
        demo = runpy.run_path(
            str(
                EXAMPLES_DIR
                / "unofficial-sample"
                / "lightrag_llamaindex_direct_demo.py"
            ),
            run_name="demo",
        )
        result = await demo["llm_model_func"](
            "hello", system_prompt="be brief", stream=False
        )

    assert len(requests) == 1
    assert requests[0]["model"] == "gpt-6-luna"
    assert [message["content"] for message in requests[0]["messages"]] == [
        "be brief",
        "hello",
    ]
    assert requests[0]["messages"][-1]["role"] == "user"
    assert result == "mocked reply"
