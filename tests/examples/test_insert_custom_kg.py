"""Run the custom KG example end to end on the default local storages."""

import runpy

import networkx as nx
import numpy as np
import pytest

import lightrag.lightrag as lightrag_module
from lightrag.utils import EmbeddingFunc, Tokenizer
from tests.examples._demo_source import EXAMPLES_DIR


class _CharTokenizer:
    def encode(self, content):
        return [ord(char) for char in content]

    def decode(self, tokens):
        return "".join(chr(token) for token in tokens)


async def _embed(texts, **kwargs):
    return np.ones((len(texts), 8), dtype=np.float32)


@pytest.mark.offline
def test_example_writes_the_custom_kg(monkeypatch, tmp_path):
    openai_llm = pytest.importorskip("lightrag.llm.openai")
    monkeypatch.setattr(
        openai_llm,
        "openai_embed",
        EmbeddingFunc(embedding_dim=8, func=_embed, model_name="stub"),
    )
    # The default tokenizer may download its encoding.
    monkeypatch.setattr(
        lightrag_module,
        "TiktokenTokenizer",
        lambda *args: Tokenizer("stub", _CharTokenizer()),
    )
    # A WORKSPACE set in the environment would move the output to a subfolder.
    monkeypatch.setenv("WORKSPACE", "")
    monkeypatch.chdir(tmp_path)

    runpy.run_path(str(EXAMPLES_DIR / "insert_custom_kg.py"), run_name="__main__")

    graph = nx.read_graphml(
        tmp_path / "custom_kg" / "graph_chunk_entity_relation.graphml"
    )
    assert set(graph.nodes) == {
        "CompanyA",
        "ProductX",
        "PersonA",
        "UniversityB",
        "CityC",
        "EventY",
    }
    assert {frozenset(edge) for edge in graph.edges} == {
        frozenset({"CompanyA", "ProductX"}),
        frozenset({"PersonA", "UniversityB"}),
        frozenset({"CityC", "EventY"}),
    }
