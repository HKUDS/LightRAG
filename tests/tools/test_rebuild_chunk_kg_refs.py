"""Offline rebuild of the chunk -> objects forward index.

A new tool: no existing test drives it. The ingestion side of the index is
pinned in tests/extraction/test_write_ahead_indexes.py; here a real JSON /
NetworkX workspace is ingested, its forward rows are dropped to model data
indexed before the index existed, and the tool must write them back.
"""

import argparse

import pytest

from lightrag.config_store import (
    CONFIG_KEY_REGISTRY,
    CORPUS_VERSION_SUFFIX,
    read_corpus_version,
)
from lightrag.constants import GRAPH_FIELD_SEP
from lightrag.tools import rebuild_chunk_kg_refs as tool
from lightrag.tools.rebuild_chunk_kg_refs import (
    _print_report,
    rebuild_chunk_kg_refs,
)

from lightrag.utils import make_relation_chunk_key

pytestmark = pytest.mark.offline

FULL = {
    "entity_names": ["Atlas", "Borealis"],
    "relation_pairs": [["Atlas", "Borealis"]],
}
EMPTY = {"entity_names": [], "relation_pairs": []}


async def _extract_nothing(chunks, *args, **kwargs):
    return [({}, {}) for _ in chunks]


async def _ingest_old_workspace(rag):
    """Doc A names Atlas~Borealis, doc B extracted nothing; then the forward
    rows are dropped, as on data indexed before the index existed."""
    await rag.ainsert("alpha text", ids=["A"], file_paths=["A.txt"])
    extract = rag._process_extract_entities
    rag._process_extract_entities = _extract_nothing
    await rag.ainsert("beta text", ids=["B"], file_paths=["B.txt"])
    rag._process_extract_entities = extract
    (a,) = (await rag.doc_status.get_by_id("A"))["chunks_list"]
    (b,) = (await rag.doc_status.get_by_id("B"))["chunks_list"]
    assert [_fields(r) for r in await rag.chunk_kg_refs.get_by_ids([a, b])] == [
        FULL,
        EMPTY,
    ], "ingestion writes the rows the tool must reproduce"
    await rag.chunk_kg_refs.drop()
    return a, b


def _fields(row):
    return {k: row[k] for k in ("entity_names", "relation_pairs")} if row else row


@pytest.mark.asyncio
@pytest.mark.parametrize("lossy_batch_reads", [False, True])
async def test_rebuild_reproduces_the_rows_ingestion_writes(
    creation_rag, monkeypatch, lossy_batch_reads
):
    """``lossy_batch_reads``: ``get_by_ids`` answers every key with a miss, as
    a backend may on a failed read; the strict point reads must still find
    the tracking rows, each matched to its own key (one batch, so several
    misses are confirmed together). Otherwise batches of one make every read
    span several pages. B
    is stored as RAG-Anything leaves a document whose multimodal step is
    pending: it reads back as PREPROCESSED, but its text was indexed, so its
    chunk gets a row."""
    rag = creation_rag
    a, b = await _ingest_old_workspace(rag)
    if not lossy_batch_reads:
        monkeypatch.setattr(tool, "_BATCH", 1)
    await rag.doc_status.upsert(
        {"B": {**await rag.doc_status.get_by_id("B"), "multimodal_processed": False}}
    )
    if lossy_batch_reads:
        for store in (rag.entity_chunks, rag.relation_chunks, rag.chunk_kg_refs):

            async def misses(keys):
                return [None] * len(keys)

            monkeypatch.setattr(store, "get_by_ids", misses)

    flushes = []
    flush = rag.chunk_kg_refs.index_done_callback

    async def counted_flush():
        flushes.append(1)
        await flush()

    monkeypatch.setattr(rag.chunk_kg_refs, "index_done_callback", counted_flush)

    async def version():
        return await read_corpus_version(rag.configuration_storage, rag.workspace)

    before = await version()
    dry = await rebuild_chunk_kg_refs(rag)
    assert (dry.rows_new, dry.rows_new_empty, dry.untracked) == (2, 1, 0)
    assert await rag.chunk_kg_refs.get_by_id_strict(a) is None, "dry run wrote"
    assert flushes == []
    assert await version() == before, "a dry run moved the corpus version"

    report = await rebuild_chunk_kg_refs(rag, apply=True)
    assert flushes, "the written rows were never flushed"
    # The rows change what a doc_ids query retrieves: cached answers expire.
    written = await version()
    assert written != before
    assert (report.entities, report.relations) == (2, 1)
    assert (report.rows_new, report.rows_new_empty) == (2, 1)
    assert _fields(await rag.chunk_kg_refs.get_by_id_strict(a)) == FULL
    assert _fields(await rag.chunk_kg_refs.get_by_id_strict(b)) == EMPTY

    again = await rebuild_chunk_kg_refs(rag, apply=True)
    assert (again.rows_new, again.rows_extended, again.rows_unchanged) == (0, 0, 2)
    assert await version() == written, "a run that wrote nothing moved it"


@pytest.mark.asyncio
async def test_untracked_objects_are_reported_and_added_after_repair(
    creation_rag, capsys
):
    """An object without a tracking row is never guessed from ``source_id``:
    it is in no row and the report says to repair tracking. After the repair a
    rerun adds it to the row that already exists, keeping every stored name.
    A relation whose endpoint holds the tracking-key separator is reported
    apart: its key could name another pair's row, and no tracking repair
    changes that; two clean names whose concatenation spells the separator
    are not. A relation's endpoints are in its chunk's row even when an
    endpoint's own tracking omits it."""
    rag = creation_rag
    a, _ = await _ingest_old_workspace(rag)
    await rag.chunk_kg_refs.upsert(
        {a: {"entity_names": ["Atlas", "Legacy"], "relation_pairs": []}}
    )
    await rag.entity_chunks.upsert({"Borealis": {"chunk_ids": [], "count": 0}})
    graph = rag.chunk_entity_relation_graph
    odd = f"Q{GRAPH_FIELD_SEP}Z"
    for name in ("Orphan", odd):
        await graph.upsert_node(
            name,
            {"entity_id": name, "entity_type": "x", "description": "d", "source_id": a},
        )
    await graph.upsert_edge("Atlas", odd, {"source_id": a, "weight": 1.0})
    # Two clean names whose concatenation spells the separator.
    left, right = GRAPH_FIELD_SEP[:3], GRAPH_FIELD_SEP[3:]
    for name in (left, right):
        await graph.upsert_node(
            name,
            {"entity_id": name, "entity_type": "x", "description": "d", "source_id": a},
        )
        await rag.entity_chunks.upsert({name: {"chunk_ids": [a], "count": 1}})
    await graph.upsert_edge(left, right, {"source_id": a, "weight": 1.0})
    await rag.relation_chunks.upsert(
        {
            make_relation_chunk_key("Atlas", odd): {"chunk_ids": [a], "count": 1},
            make_relation_chunk_key(left, right): {"chunk_ids": [a], "count": 1},
        }
    )

    report = await rebuild_chunk_kg_refs(rag, apply=True)
    assert (report.untracked_entities, report.untracked_relations) == (2, 0)
    assert set(report.untracked_sample) == {"entity 'Orphan'", f"entity {odd!r}"}
    assert report.ambiguous_sample == [f"'Atlas' ~ {odd!r}"]
    assert report.rows_extended == 1
    assert _fields(await rag.chunk_kg_refs.get_by_id_strict(a)) == {
        "entity_names": sorted(["Atlas", "Borealis", "Legacy", left, right]),
        "relation_pairs": sorted([["Atlas", "Borealis"], sorted([left, right])]),
    }
    _print_report(report)
    untracked, ambiguous = capsys.readouterr().err.strip().split("\n")
    assert "Run lightrag-repair-chunk-tracking" in untracked
    assert "1 relations have an entity name containing" in ambiguous
    assert "repairing chunk tracking does not change" in ambiguous

    # The repaired row also names a placeholder and a deleted chunk: neither
    # is a chunk the tool may write a row for.
    await rag.entity_chunks.upsert(
        {"Orphan": {"chunk_ids": [a, "manual_creation", "chunk-gone"], "count": 3}}
    )
    rerun = await rebuild_chunk_kg_refs(rag, apply=True)
    assert (rerun.untracked, rerun.rows_extended, rerun.chunks_absent) == (1, 1, 1)
    assert (await rag.chunk_kg_refs.get_by_id_strict(a))["entity_names"] == sorted(
        ["Atlas", "Borealis", "Legacy", "Orphan", left, right]
    )
    for key in ("manual_creation", "chunk-gone"):
        assert await rag.chunk_kg_refs.get_by_id_strict(key) is None


@pytest.mark.asyncio
async def test_allow_empty_graph_gives_every_chunk_an_empty_row(creation_rag):
    """The refusal itself is pinned by ``test_cli[refused]``."""
    rag = creation_rag
    await _ingest_old_workspace(rag)
    await rag.chunk_entity_relation_graph.drop()
    report = await rebuild_chunk_kg_refs(rag, apply=True, allow_empty_graph=True)
    assert report.rows_new_empty == 2


@pytest.mark.asyncio
async def test_cli_opens_nothing_before_the_writers_stopped_confirmation(
    monkeypatch,
):
    built = []
    monkeypatch.setattr(tool, "_build_rag", lambda: built.append(1))
    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    args = argparse.Namespace(
        apply=True, yes=False, allow_empty_graph=False, spool_dir=None
    )
    assert await tool.run(args) is True
    assert built == []


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["dry_run", "refused", "retained"])
async def test_cli(creation_rag, monkeypatch, capsys, outcome):
    """A dry run succeeds without writing; a refusal, or a write the flush
    did not land, exits non-zero, explained on stderr."""
    rag = creation_rag
    await _ingest_old_workspace(rag)
    built = []

    def build():
        built.append(rag)
        return rag

    monkeypatch.setattr(tool, "_build_rag", build)
    moves = []

    async def advance(config, workspace, *, source):
        moves.append(source)
        return True

    monkeypatch.setattr(tool, "advance_corpus_version", advance)
    writes = []

    async def record(data):
        writes.append(data)

    monkeypatch.setattr(rag.chunk_kg_refs, "upsert", record)
    if outcome == "refused":
        await rag.chunk_entity_relation_graph.drop()

    async def retained():
        return True

    if outcome == "retained":
        monkeypatch.setattr(rag.chunk_kg_refs, "has_retained_writes", retained)
    args = argparse.Namespace(
        apply=outcome in ("refused", "retained"),
        yes=True,
        allow_empty_graph=False,
        spool_dir=None,
    )

    ok = await tool.run(args)

    out, err = capsys.readouterr()
    assert ok is (outcome == "dry_run")
    assert built == [rag]
    assert len(writes) == (outcome == "retained")
    if outcome == "dry_run":
        assert "Rows to write: 2 new (1 of them empty)" in out
    if outcome == "refused":
        assert "the graph is empty while 2 PROCESSED documents exist" in err
    if outcome == "retained":
        assert "writes still buffered after flush" in err
    # A failed run that may have landed rows moves the corpus version too;
    # the others wrote none.
    assert moves == (
        ["lightrag-rebuild-chunk-kg-refs"] if outcome == "retained" else []
    )
    assert set(moves) <= set(CONFIG_KEY_REGISTRY[CORPUS_VERSION_SUFFIX].writers)


def test_build_rag_opens_the_configured_workspace(monkeypatch):
    import lightrag

    opened = {}
    monkeypatch.setattr(lightrag, "LightRAG", lambda **kwargs: opened.update(kwargs))
    # The server sanitizes this name to "off_line"; the tool must open the same.
    monkeypatch.setenv("WORKSPACE", "off-line")
    monkeypatch.setenv("LIGHTRAG_GRAPH_STORAGE", "Neo4JStorage")
    monkeypatch.setenv("LIGHTRAG_KV_STORAGE", "PGKVStorage")
    tool._build_rag()
    assert opened["workspace"] == "off_line"
    assert (opened["graph_storage"], opened["kv_storage"]) == (
        "Neo4JStorage",
        "PGKVStorage",
    )
    assert opened["vector_storage"] == "NoopVectorDBStorage"
