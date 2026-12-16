import pytest
import networkx as nx
from lightrag.kg.shared_storage import initialize_share_data
from lightrag.kg.networkx_impl import NetworkXStorage


pytestmark = pytest.mark.offline


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("edges", "max_depth", "max_nodes", "expected_nodes", "expected_truncated"),
    [
        # Diamond A-B, A-C, B-D, C-D: duplicate queue entries from multi-parent
        # traversal must not report truncation when all nodes are returned.
        ([("A", "B"), ("A", "C"), ("B", "D"), ("C", "D")], 2, 4, 4, False),
        # Triangle A-B, A-C, B-C at max_depth=1: B's neighbor C is a sibling at
        # the same depth that is visited right after B, not a skipped node.
        ([("A", "B"), ("A", "C"), ("B", "C")], 1, 3, 3, False),
        # A third depth-1 neighbor dropped by max_nodes is real truncation.
        ([("A", "B"), ("A", "C"), ("B", "C"), ("A", "D")], 1, 3, 3, True),
        # A node beyond max_depth with max_nodes reached is still truncation.
        ([("A", "B"), ("B", "C")], 1, 2, 2, True),
    ],
    ids=["diamond", "same-depth-sibling", "max-nodes-cut", "beyond-max-depth"],
)
async def test_get_knowledge_graph_is_truncated_only_when_nodes_are_omitted(
    tmp_path, edges, max_depth, max_nodes, expected_nodes, expected_truncated
):
    """is_truncated must be True only if a reachable node was left out."""
    initialize_share_data()
    storage = NetworkXStorage(
        namespace="test_graph_truncation",
        workspace="ws",
        global_config={"working_dir": str(tmp_path)},
        embedding_func=None,
    )
    await storage.initialize()
    storage._graph = nx.Graph(edges)

    result = await storage.get_knowledge_graph(
        "A", max_depth=max_depth, max_nodes=max_nodes
    )
    assert len(result.nodes) == expected_nodes
    assert result.is_truncated is expected_truncated
