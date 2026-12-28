"""Check which OpenAI models the demos select, without calling a provider."""

import os
import shutil
from unittest.mock import AsyncMock, Mock

import pytest

from lightrag.llm import openai as openai_llm
from tests.examples._demo_source import load_demo_definition

pytestmark = pytest.mark.offline


@pytest.mark.parametrize(
    "demo, initializer",
    [
        ("lightrag_openai_mongodb_graph_demo.py", "initialize_rag"),
        ("lightrag_openai_opensearch_graph_demo.py", "initialize_rag"),
        ("lightrag_ag2_multiagent_demo.py", "setup_lightrag"),
    ],
)
async def test_demo_calls_its_configured_model(
    demo, initializer, tmp_path, monkeypatch
):
    complete = AsyncMock()
    monkeypatch.setattr(openai_llm, "openai_complete_if_cache", complete)
    constructor = Mock(return_value=AsyncMock())
    initialize = load_demo_definition(
        demo,
        initializer,
        {
            "os": os,
            "shutil": shutil,
            "LightRAG": constructor,
            "WORKING_DIR": str(tmp_path / "rag"),
            "SAMPLE_TEXT": "A short offline text.",
            "create_embedding_function_instance": AsyncMock(),
            "openai_embed": Mock(),
            "openai_complete": openai_llm.openai_complete,
            "gpt_4o_mini_complete": openai_llm.gpt_4o_mini_complete,
        },
    )

    await initialize()
    config = constructor.call_args.kwargs
    await config["llm_model_func"](
        "test",
        hashing_kv=Mock(global_config=config),
        **config.get("llm_model_kwargs", {}),
    )

    assert complete.await_args.args[0] == "gpt-6-luna"
    assert complete.await_args.kwargs["reasoning_effort"] == "low"


@pytest.mark.parametrize(
    "model, expected",
    [
        (None, {"model": "gpt-6-luna", "reasoning_effort": "none"}),
        ("custom-model", {"model": "custom-model"}),
    ],
)
def test_ag2_agents_and_manager_share_the_model_config(model, expected, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "offline-placeholder")
    if model is None:
        monkeypatch.delenv("OPENAI_MODEL", raising=False)
    else:
        monkeypatch.setenv("OPENAI_MODEL", model)
    agent = Mock()
    manager = Mock()
    namespace = {
        "os": os,
        "LLMConfig": dict,
        "AssistantAgent": agent,
        "UserProxyAgent": Mock(),
        "GroupChat": Mock(),
        "GroupChatManager": manager,
    }
    for name in ("create_llm_config", "create_agents", "run_multiagent_query"):
        load_demo_definition("lightrag_ag2_multiagent_demo.py", name, namespace)

    agents = namespace["create_agents"]()
    namespace["run_multiagent_query"](*agents, "question")

    configs = [call.kwargs["llm_config"] for call in agent.call_args_list]
    configs.append(manager.call_args.kwargs["llm_config"])
    expected = {"api_key": "offline-placeholder", "api_type": "openai", **expected}
    assert configs == [expected] * 4
