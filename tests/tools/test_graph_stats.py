"""Tests for ``lightrag.tools.graph_stats`` (the read-only graph report, issue #5253).

The figures test runs against the real ``NetworkXStorage``; the integrity,
cursor and refusal tests use a small fake, because a healthy NetworkX graph
cannot hold dangling edges, duplicate pair rows or vanishing nodes on demand.
"""

import json

import pytest

from lightrag.exceptions import StorageCapabilityError
from lightrag.kg.networkx_impl import NetworkXStorage
from lightrag.kg.shared_storage import initialize_share_data
from lightrag.tools import export_graph as eg
from lightrag.tools import graph_stats as gs
from lightrag.utils import EmbeddingFunc

pytestmark = pytest.mark.offline


def _node(entity_type, *, description="d", source_id="chunk-1"):
    props = {"entity_type": entity_type}
    if description is not None:
        props["description"] = description
    if source_id is not None:
        props["source_id"] = source_id
    return props


# Two components plus an isolated node. Degrees: hub 4, a 2, b 2, c/d/x/y 1,
# z 0 -- a and b tie, so the top-hub tie-break on the label is visible.
_NODES = {
    "hub": _node("organization"),
    "b": _node("person"),
    "a": _node("person"),
    "c": _node("person"),
    "d": _node("location"),
    "x": _node("organization"),
    "y": _node("organization"),
    "z": _node("", description=None, source_id=None),
}
_EDGES = [
    ("hub", "a", {"description": "e", "source_id": "chunk-1"}),
    ("hub", "b", {"description": "e", "source_id": "chunk-1"}),
    ("hub", "c", {"description": "e", "source_id": "chunk-1"}),
    ("hub", "d", {"description": "e", "source_id": "chunk-1"}),
    ("a", "b", {"description": "e"}),
    ("x", "y", {"description": "e", "source_id": "chunk-2"}),
]


async def _never_embed(*_args, **_kwargs):
    raise RuntimeError("graph stats tests never embed")


async def _networkx(tmp_path) -> NetworkXStorage:
    initialize_share_data()
    storage = NetworkXStorage(
        namespace="chunk_entity_relation",
        workspace="ws",
        global_config={"working_dir": str(tmp_path / "rag")},
        embedding_func=EmbeddingFunc(embedding_dim=1, func=_never_embed),
    )
    await storage.initialize()
    await storage.upsert_nodes_batch([(k, dict(v)) for k, v in _NODES.items()])
    await storage.upsert_edges_batch([(s, t, dict(p)) for s, t, p in _EDGES])
    return storage


class FakeGraph:
    """Bounded-iteration graph whose label cursor holds the only connection."""

    def __init__(self, labels, nodes, edges):
        self.workspace = "fake"
        self._labels = labels
        self._nodes = nodes
        self._edges = edges
        self.label_cursor_open = False

    async def iter_labels(self, batch_size):
        self.label_cursor_open = True
        try:
            for i in range(0, len(self._labels), batch_size):
                yield self._labels[i : i + batch_size]
        finally:
            self.label_cursor_open = False

    async def get_nodes_batch(self, node_ids):
        if self.label_cursor_open:
            raise TimeoutError("no free connection while the label cursor is open")
        return {n: dict(self._nodes[n]) for n in node_ids if n in self._nodes}

    async def iter_edges(self, batch_size):
        for i in range(0, len(self._edges), batch_size):
            yield [dict(e) for e in self._edges[i : i + batch_size]]

    async def finalize(self):
        pass


def _faulty_graph():
    # "gone" is listed but has vanished by the node read; "ghost" was never a
    # node. a-b is stored in both directions and must count once.
    labels = ["a", "b", "c", "a", "gone"]
    nodes = {n: _node("thing") for n in ("a", "b", "c")}
    edges = [
        {"source": "a", "target": "b", "description": "e", "source_id": "s"},
        {"source": "b", "target": "a", "description": "e", "source_id": "s"},
        {"source": "c", "target": "c", "description": "e", "source_id": "s"},
        {"source": "c", "target": "ghost", "description": "e", "source_id": "s"},
        {"source": "c", "target": "gone", "description": "e", "source_id": "s"},
    ]
    return FakeGraph(labels, nodes, edges)


async def test_report_figures_on_networkx(tmp_path):
    storage = await _networkx(tmp_path)

    # batch_size 1 drives the multi-batch path of every phase.
    report = (await gs.collect_graph_stats(storage, batch_size=1, top=2)).as_dict()

    assert (report["nodes"], report["edges"], report["edge_rows"]) == (8, 6, 6)
    assert (report["consistent"], report["integrity_ok"]) == (True, True)
    assert report["workspace"] == "ws"
    assert report["entity_types"] == {
        "distinct": 3,
        "top": [
            {"type": "organization", "count": 3},
            {"type": "person", "count": 3},
        ],
        "other": 1,
    }
    # Sorted degrees 0,1,1,1,1,2,2,4: nearest-rank median is the 4th value.
    assert report["degree"] == {
        "min": 0,
        "max": 4,
        "mean": 1.5,
        "median": 1,
        "p90": 4,
        "p99": 4,
        "isolated": 1,
        "isolated_examples": ["z"],
        "top_hubs": [{"entity": "hub", "degree": 4}, {"entity": "a", "degree": 2}],
    }
    assert report["components"] == {
        "count": 3,
        "largest": 5,
        "largest_share": 0.625,
        "singletons": 1,
        "size_distribution": [
            {"size": 5, "components": 1},
            {"size": 2, "components": 1},
        ],
    }
    integrity = report["integrity"]
    assert integrity["nodes_missing"] == {
        "entity_type": {"count": 1, "examples": ["z"]},
        "description": {"count": 1, "examples": ["z"]},
        "source_id": {"count": 1, "examples": ["z"]},
    }
    assert integrity["edges_missing"]["source_id"]["count"] == 1
    assert integrity["edges_missing"]["description"]["count"] == 0


async def test_integrity_findings_and_cursor_order():
    fake = _faulty_graph()

    report = await gs.collect_graph_stats(fake, batch_size=2)
    out = report.as_dict()

    # The fake raises if a node is read while the label cursor is open.
    assert out["nodes"] == 3
    assert out["duplicate_labels_skipped"] == 1
    assert out["vanished_nodes"] == {"count": 1, "examples": ["gone"]}
    assert (out["edge_rows"], out["edges"]) == (5, 4)
    assert out["integrity"]["self_loops"] == {"count": 1, "examples": ["c"]}
    assert out["integrity"]["dangling_edges"] == {
        "count": 2,
        "examples": [["c", "ghost"], ["c", "gone"]],
    }
    assert (out["consistent"], out["integrity_ok"]) == (False, False)
    # Only the a-b pair counts toward degree, once despite its two rows; the
    # self-loop and the dangling edges add nothing to c.
    assert out["degree"]["top_hubs"] == [
        {"entity": "a", "degree": 1},
        {"entity": "b", "degree": 1},
    ]
    assert out["degree"]["isolated_examples"] == ["c"]
    assert out["components"]["count"] == 2


async def test_backend_without_bounded_iteration_is_refused():
    class NoIteration(FakeGraph):
        async def iter_labels(self, batch_size):
            raise StorageCapabilityError("NoIteration does not support it")
            yield []  # pragma: no cover

    with pytest.raises(gs.StatsError, match="does not fall back"):
        await gs.collect_graph_stats(NoIteration([], {}, []))


@pytest.mark.parametrize(
    ("flags", "exit_code"), [([], 0), (["--fail-on-integrity"], gs.INTEGRITY_EXIT_CODE)]
)
def test_cli_prints_json_and_gates_on_integrity(monkeypatch, capsys, flags, exit_code):
    async def _fake_storage(backend, workspace):
        assert (backend, workspace) == ("FakeStorage", "space1")
        return _faulty_graph()

    monkeypatch.setattr(eg, "_build_graph_storage", _fake_storage)
    argv = ["--graph-storage", "FakeStorage", "--workspace", "space1", *flags]

    if exit_code:
        with pytest.raises(SystemExit) as raised:
            gs.main(argv)
        assert raised.value.code == exit_code
    else:
        gs.main(argv)

    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["graph_storage"] == "FakeStorage"
    assert report["integrity"]["dangling_edges"]["count"] == 2
    assert "2 dangling edge(s) and 1 self-loop(s)" in captured.err
