import asyncio

import pytest

from lightrag.kg import memgraph_impl
from lightrag.kg.memgraph_impl import MemgraphStorage


pytestmark = pytest.mark.offline


class _FakeNode(dict):
    def __init__(self, node_id: int, entity_id: str, **properties):
        super().__init__(entity_id=entity_id, **properties)
        self.id = node_id


class _FakeResult:
    def __init__(self, record):
        self._record = record

    async def single(self):
        return self._record

    async def consume(self):
        return None


class _FakeSession:
    def __init__(self, record, calls):
        self._record = record
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, parameters=None, **kwargs):
        if parameters is None:
            parameters = kwargs
        self._calls.append((query, parameters))
        return _FakeResult(self._record)


class _FakeDriver:
    def __init__(self, record, calls):
        self._record = record
        self._calls = calls

    def session(self, **kwargs):
        return _FakeSession(self._record, self._calls)


def _make_storage(record, workspace="test"):
    calls = []
    storage = MemgraphStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace=workspace,
    )
    storage._driver = _FakeDriver(record, calls)
    storage._DATABASE = "memgraph"
    return storage, calls


@pytest.mark.asyncio
async def test_get_knowledge_graph_preserves_isolated_start_node():
    start_node = _FakeNode(1, "Start", description="isolated")
    storage, calls = _make_storage(
        {
            "node_info": [{"node": start_node}],
            "relationships": [],
            "is_truncated": False,
        }
    )

    result = await storage.get_knowledge_graph("Start", max_depth=0, max_nodes=1)

    # Verify result data: isolated node must appear with correct labels and properties
    assert len(result.nodes) == 1
    assert result.nodes[0].labels == ["Start"]
    assert result.nodes[0].properties["entity_id"] == "Start"
    assert result.edges == []
    assert result.is_truncated is False

    # Verify query parameters: max_other_nodes must reserve a slot for the start node
    assert len(calls) == 1
    _, params = calls[0]
    assert params["entity_id"] == "Start"
    assert params["max_nodes"] == 1
    assert (
        params["max_other_nodes"] == 0
    )  # max_nodes - 1 = 0, start node occupies the only slot


@pytest.mark.asyncio
async def test_get_knowledge_graph_reserves_capacity_for_start_node_when_truncating():
    start_node = _FakeNode(1, "Start")
    storage, calls = _make_storage(
        {
            "node_info": [{"node": start_node}],
            "relationships": [],
            "is_truncated": True,
        }
    )

    result = await storage.get_knowledge_graph("Start", max_depth=2, max_nodes=2)

    # Verify truncation is reflected in result
    assert result.is_truncated is True
    assert len(result.nodes) == 1
    assert result.edges == []

    # Verify max_other_nodes leaves exactly one slot for the start node
    assert len(calls) == 1
    _, params = calls[0]
    assert params["max_nodes"] == 2
    assert (
        params["max_other_nodes"] == 1
    )  # max_nodes - 1 = 1, start node always included


@pytest.mark.asyncio
async def test_get_knowledge_graph_max_nodes_zero_does_not_underflow():
    """max_other_nodes must not go negative when max_nodes=0."""
    storage, calls = _make_storage(
        {
            "node_info": [],
            "relationships": [],
            "is_truncated": False,
        }
    )

    await storage.get_knowledge_graph("Start", max_depth=1, max_nodes=0)

    _, params = calls[0]
    assert params["max_other_nodes"] == 0  # max(0 - 1, 0) = 0, no underflow


# Workspace names the core API accepts (validate_workspace only rejects path
# separators and a leading "$") that are not plain Cypher identifiers.
_QUOTING_WORKSPACES = ["o'brien", "a`b", "my-ws"]


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace", _QUOTING_WORKSPACES)
async def test_get_knowledge_graph_binds_raw_workspace_label(workspace):
    """The BFS path filter compares labels(n) to the raw label as a parameter.

    Interpolating the backtick-escaped label into a string literal broke the
    query for a quote and made it match nothing for a backtick.
    """
    storage, calls = _make_storage(
        {"node_info": [], "relationships": [], "is_truncated": False},
        workspace=workspace,
    )

    await storage.get_knowledge_graph("Start", max_depth=2, max_nodes=5)

    assert len(calls) == 1
    query, params = calls[0]
    assert "$workspace_label IN labels(n)" in query
    assert f"'{storage._get_workspace_label()}'" not in query
    assert params["workspace_label"] == workspace


@pytest.mark.asyncio
@pytest.mark.parametrize("workspace", _QUOTING_WORKSPACES)
async def test_initialize_creates_index_on_quoted_label(workspace, monkeypatch):
    calls = []
    init_lock = asyncio.Lock()
    monkeypatch.setattr(memgraph_impl, "get_data_init_lock", lambda: init_lock)
    monkeypatch.setattr(
        memgraph_impl.AsyncGraphDatabase,
        "driver",
        lambda *args, **kwargs: _FakeDriver(None, calls),
    )
    storage = MemgraphStorage(
        namespace="chunk_entity_relation",
        global_config={"max_graph_nodes": 1000},
        embedding_func=None,
        workspace=workspace,
    )

    await storage.initialize()

    index_queries = [q for q, _ in calls if q.startswith("CREATE INDEX")]
    escaped = workspace.replace("`", "``")
    assert index_queries == [f"CREATE INDEX ON :`{escaped}`(entity_id)"]
    # The index stays, and the uniqueness constraint is created beside it.
    assert [q for q, _ in calls if q.startswith("CREATE CONSTRAINT")] == [
        f"CREATE CONSTRAINT ON (n:`{escaped}`) ASSERT n.entity_id IS UNIQUE"
    ]
