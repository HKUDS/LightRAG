"""Knowledge-graph retrieval restricted to selected documents (``doc_ids``).

The algorithm is the chunk-first funnel: filtered chunk searches give a
pool of chunks, the chunk -> objects forward index (``chunk_kg_refs``) turns
the pool into a sub-graph, and local / global retrieval run on that
sub-graph. This module holds the helpers (``naive`` shares its row check,
``rows_in_selection``); the call sites stay in ``lightrag.operate``.
Mechanism, bounds, residues and rejected alternatives:
docs/design/DocIdsGraphQueries.md.

Rules a caller must know:

* Nothing here runs without ``doc_ids``: the unfiltered query path never
  calls into this module.
* Scores are exact cosine similarities computed in process from stored
  vectors, and the store's ``cosine_better_than_threshold`` applies
  unchanged.
* Every record that reaches the context goes through ``scope_records``, and
  the merged chunks through ``drop_chunks_outside``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from lightrag.base import BaseKVStorage, BaseVectorStorage
from lightrag.constants import (
    DEFAULT_QUERY_PRIORITY,
    GRAPH_FIELD_SEP,
    RELATION_NO_EVIDENCE_SOURCE_IDS,
)
from lightrag.utils import (
    compute_mdhash_id,
    logger,
    make_relation_vdb_ids,
    split_string_by_multi_markers,
    wait_tasks_with_drain,
)

# Vectors read per get_vectors_by_ids call, and calls in flight at once.
# Measured peak for 2,000 candidates: about 110 MB at 3,072 dimensions,
# 38 MB at 1,024.
VECTOR_FETCH_BATCH = 256
VECTOR_FETCH_CONCURRENCY = 4


def cosine_scores(
    query_embedding: list[float], vectors: dict[str, list[float]]
) -> dict[str, float]:
    """Cosine similarity of each vector to the query, in one matrix product.

    A zero or non-finite vector scores 0, as ``lightrag.utils.cosine_similarity``.
    """
    if not vectors:
        return {}
    ids = list(vectors)
    matrix = np.asarray([vectors[i] for i in ids], dtype=np.float64)
    query_vec = np.asarray(query_embedding, dtype=np.float64)
    with np.errstate(all="ignore"):
        dots = matrix @ query_vec
        denoms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query_vec)
        scores = np.where(
            (denoms == 0) | ~np.isfinite(denoms) | ~np.isfinite(dots),
            0.0,
            dots / denoms,
        )
    return dict(zip(ids, scores.tolist()))


def rank_scores(
    scores: dict[str, float], threshold: float, top_k: int
) -> list[tuple[float, str]]:
    """``(score, id)`` best first, at or above ``threshold``, at most ``top_k``.

    Equal scores are ordered by id, so the result does not depend on the
    order the store returned the vectors in.
    """
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return [(score, i) for i, score in ranked if score >= threshold][:top_k]


async def score_vdb_ids(
    vdb: BaseVectorStorage, ids: Iterable[str], query_embedding: list[float]
) -> dict[str, float]:
    """The cosine score of each of ``ids`` the store holds; absent ids are
    left out.

    Vectors are read in batches of ``VECTOR_FETCH_BATCH``, at most
    ``VECTOR_FETCH_CONCURRENCY`` at once, and dropped once scored. Each batch
    yields before giving up its place, so a store whose read never waits (an
    in-process one) still lets other requests run. One failed batch cancels
    the others, and its error is raised unchanged.
    """
    ids = sorted(set(ids))
    scores: dict[str, float] = {}
    semaphore = asyncio.Semaphore(VECTOR_FETCH_CONCURRENCY)

    async def _score_batch(batch: list[str]) -> None:
        async with semaphore:
            vectors = await vdb.get_vectors_by_ids(batch)
            scores.update(cosine_scores(query_embedding, vectors))
            await asyncio.sleep(0)

    tasks = [
        asyncio.ensure_future(_score_batch(ids[start : start + VECTOR_FETCH_BATCH]))
        for start in range(0, len(ids), VECTOR_FETCH_BATCH)
    ]
    try:
        await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return scores


# The pool takes POOL_WIDENING times chunk_top_k rows from each search, and the
# sub-graph keeps at most MAX_SUBGRAPH_OBJECTS entities and as many relations.
POOL_WIDENING = 5
MAX_SUBGRAPH_OBJECTS = 2000
STRICT_CHUNKS_PER_OBJECT = 5

REBUILD_TOOL = "lightrag-rebuild-chunk-kg-refs"


@dataclass
class SubGraph:
    """Entities and relations named by the pool's chunks, in pool order.

    ``entities[name]`` / ``relations[(a, b)]`` is the object's support: the
    pool chunks that name it, in pool order. A relation pair is sorted.
    """

    entities: dict[str, list[str]] = field(default_factory=dict)
    relations: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    chunks_without_row: int = 0


def round_robin_pool(lists: list[list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """First row of each list, then the second of each, and so on; a chunk
    already taken keeps its first position."""
    pool: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rank in range(max((len(rows) for rows in lists), default=0)):
        for rows in lists:
            if rank < len(rows):
                chunk_id = rows[rank].get("id")
                if chunk_id and chunk_id not in seen:
                    seen.add(chunk_id)
                    pool.append(rows[rank])
    return pool


def rows_in_selection(
    chunks_vdb: BaseVectorStorage,
    rows: list[dict[str, Any]],
    doc_ids: Collection[str],
) -> list[dict[str, Any]]:
    """The rows of a filtered chunk search whose ``full_doc_id`` is in
    ``doc_ids``. The storage contract says no other row can come back; one
    that does is dropped and logged as an error, never used."""
    allowed = set(doc_ids)
    outside = [r.get("id") for r in rows if r.get("full_doc_id") not in allowed]
    if not outside:
        return rows
    logger.error(
        f"{type(chunks_vdb).__name__} returned {len(outside)} chunk(s) "
        f"outside doc_ids, dropped: {outside[:5]}"
    )
    return [r for r in rows if r.get("full_doc_id") in allowed]


async def search_chunk_pool(
    chunks_vdb: BaseVectorStorage,
    searches: list[tuple[str, list[float] | None]],
    top_k: int,
    doc_ids: Collection[str],
) -> list[list[dict[str, Any]]]:
    """Run the filtered chunk searches concurrently and return one list per
    ``(text, embedding)``, in order; a search with an empty text gives ``[]``.

    Each list holds the store's top ``top_k`` rows restricted to ``doc_ids``,
    checked with ``rows_in_selection``. A text given twice (the keyword
    fallback sends one list to both stores) is searched once; the caller
    embeds each distinct text once, so its embedding is the same. One failed
    search cancels the others, and its error is raised unchanged.
    """
    distinct: dict[str, list[float] | None] = {}
    for text, embedding in searches:
        if text and text not in distinct:
            distinct[text] = embedding

    async def _search(text: str, embedding: list[float] | None) -> list[dict]:
        rows = await chunks_vdb.query(
            text, top_k=top_k, query_embedding=embedding, doc_ids=doc_ids
        )
        return rows_in_selection(chunks_vdb, rows, doc_ids)

    tasks = [asyncio.ensure_future(_search(t, e)) for t, e in distinct.items()]
    await wait_tasks_with_drain(tasks, context="doc_ids chunk pool")
    by_text = {text: task.result() for text, task in zip(distinct, tasks)}
    return [list(by_text[text]) if text else [] for text, _ in searches]


def _row_entities(row: Any) -> list[str]:
    names = row.get("entity_names") if isinstance(row, dict) else None
    return [n for n in names or [] if isinstance(n, str) and n]


def _row_relations(row: Any) -> list[tuple[str, str]]:
    pairs = row.get("relation_pairs") if isinstance(row, dict) else None
    return [
        tuple(sorted(p))
        for p in pairs or []
        if isinstance(p, list | tuple)
        and len(p) == 2
        and all(isinstance(n, str) and n for n in p)
    ]


async def build_sub_graph(
    chunk_kg_refs: BaseKVStorage,
    pool_ids: list[str],
    max_objects: int = MAX_SUBGRAPH_OBJECTS,
) -> SubGraph:
    """Collect the objects the pool's chunks name, walking the pool in order.

    A kind stops taking new objects at ``max_objects``; the objects it holds
    keep collecting support. The forward index is read with one plain batch
    read: a missing row means the chunk was indexed before the index existed
    (every built-in backend raises on a failed read), and such a chunk adds
    no objects. Their number is logged with the tool that writes the rows.
    """
    sub_graph = SubGraph()
    if not pool_ids:
        return sub_graph
    rows = await chunk_kg_refs.get_by_ids(pool_ids)
    for chunk_id, row in zip(pool_ids, rows, strict=True):
        if row is None:
            sub_graph.chunks_without_row += 1
            continue
        for name in _row_entities(row):
            support = sub_graph.entities.get(name)
            if support is None and len(sub_graph.entities) < max_objects:
                support = sub_graph.entities[name] = []
            if support is not None and chunk_id not in support:
                support.append(chunk_id)
        for pair in _row_relations(row):
            support = sub_graph.relations.get(pair)
            if support is None and len(sub_graph.relations) < max_objects:
                support = sub_graph.relations[pair] = []
            if support is not None and chunk_id not in support:
                support.append(chunk_id)
    if sub_graph.chunks_without_row:
        logger.warning(
            f"doc_ids: {sub_graph.chunks_without_row} of {len(pool_ids)} pool "
            "chunks have no forward-index row and add no entities or relations; "
            f"run {REBUILD_TOOL} for data indexed before the index existed"
        )
    return sub_graph


@dataclass
class DocScope:
    """Per-query state of a ``doc_ids`` KG query.

    ``chunk_docs`` caches the ``full_doc_id`` of every chunk read so far
    (``None`` for a chunk ``text_chunks`` does not hold), and ``chunk_files``
    its ``file_path``, so scoping reads each chunk at most once. Strict mode
    reads the nearest chunks again for their current extraction keys.
    """

    doc_ids: frozenset[str]
    pool_ids: list[str]
    sub_graph: SubGraph
    chunk_docs: dict[str, str | None] = field(default_factory=dict)
    chunk_files: dict[str, str] = field(default_factory=dict)
    source_less: set[tuple[str, Any]] = field(default_factory=set)
    chunk_scores: dict[str, float] | None = None

    def __post_init__(self) -> None:
        self.pool_id_set = frozenset(self.pool_ids)
        for chunk_id in self.pool_ids:
            self.chunk_docs.setdefault(chunk_id, None)


async def _kept_rows(
    vdb: BaseVectorStorage, ranked: list[tuple[float, str]]
) -> list[tuple[dict[str, Any], str]]:
    """``(row, vector id)`` for the ranked ids, in rank order; the rows have
    the fields (``created_at`` included) an ordinary search returns. An id
    deleted since it was scored is left out."""
    ids = [vdb_id for _, vdb_id in ranked]
    rows = await vdb.get_by_ids_strict(ids)
    return [(row, vdb_id) for row, vdb_id in zip(rows, ids) if row is not None]


async def _embedding(
    vdb: BaseVectorStorage, text: str, embedding: list[float] | None
) -> list[float]:
    """The embedding the caller computed, else the text embedded the way the
    store's own search would embed it."""
    if embedding is not None:
        return embedding
    return (
        await vdb.embedding_func(
            [text], context="query", _priority=DEFAULT_QUERY_PRIORITY
        )
    )[0]


async def rank_sub_graph_entities(
    entities_vdb: BaseVectorStorage,
    sub_graph: SubGraph,
    query: str,
    query_embedding: list[float] | None,
    top_k: int,
) -> list[dict[str, Any]]:
    """The sub-graph's best ``top_k`` entities for the embedding, at or above
    the store's threshold, as rows of an entity vector search.

    A name without a vector (renamed, merged or deleted since extraction)
    scores nothing and is dropped.
    """
    by_id = {
        compute_mdhash_id(name, prefix="ent-"): name for name in sub_graph.entities
    }
    if not by_id:
        return []
    embedding = await _embedding(entities_vdb, query, query_embedding)
    scores = await score_vdb_ids(entities_vdb, by_id, embedding)
    ranked = rank_scores(scores, entities_vdb.cosine_better_than_threshold, top_k)
    kept = await _kept_rows(entities_vdb, ranked)
    for row, vdb_id in kept:
        row.setdefault("entity_name", by_id[vdb_id])
    return [row for row, _ in kept]


async def rank_sub_graph_relations(
    relationships_vdb: BaseVectorStorage,
    sub_graph: SubGraph,
    query: str,
    query_embedding: list[float] | None,
    top_k: int,
) -> list[dict[str, Any]]:
    """The sub-graph's best ``top_k`` relations for the embedding, at or
    above the store's threshold, as rows of a relationship vector search.

    A pair may have a vector under both endpoint orders (old custom-KG
    imports); it is scored once, by its best vector, and takes one place.
    """
    pair_of: dict[str, tuple[str, str]] = {}
    for pair in sub_graph.relations:
        for vdb_id in make_relation_vdb_ids(*pair):
            pair_of[vdb_id] = pair
    if not pair_of:
        return []
    embedding = await _embedding(relationships_vdb, query, query_embedding)
    scores = await score_vdb_ids(relationships_vdb, pair_of, embedding)
    best: dict[tuple[str, str], tuple[float, str]] = {}
    for vdb_id, score in scores.items():
        pair = pair_of[vdb_id]
        if pair not in best or (score, vdb_id) > best[pair]:
            best[pair] = (score, vdb_id)
    ranked = rank_scores(
        {vdb_id: score for score, vdb_id in best.values()},
        relationships_vdb.cosine_better_than_threshold,
        top_k,
    )
    kept = await _kept_rows(relationships_vdb, ranked)
    for row, vdb_id in kept:
        row.setdefault("src_id", pair_of[vdb_id][0])
        row.setdefault("tgt_id", pair_of[vdb_id][1])
    return [row for row, _ in kept]


def source_chunk_ids(record: dict[str, Any]) -> list[str]:
    """The real chunk ids of a graph record's ``source_id``, in order."""
    return [
        chunk_id
        for chunk_id in split_string_by_multi_markers(
            record.get("source_id") or "", [GRAPH_FIELD_SEP]
        )
        if chunk_id and chunk_id not in RELATION_NO_EVIDENCE_SOURCE_IDS
    ]


async def read_chunk_docs(
    text_chunks: BaseKVStorage, scope: DocScope, chunk_ids: Iterable[str]
) -> None:
    """Fill ``scope.chunk_docs`` for the chunk ids not read yet, in one batch.

    Pool chunks are known to be in the selection and are never read.
    """
    wanted = sorted({c for c in chunk_ids if c not in scope.chunk_docs})
    if not wanted:
        return
    rows = await text_chunks.get_by_ids(wanted)
    for chunk_id, row in zip(wanted, rows, strict=True):
        if not isinstance(row, dict):
            scope.chunk_docs[chunk_id] = None
            continue
        scope.chunk_docs[chunk_id] = row.get("full_doc_id")
        if row.get("file_path"):
            scope.chunk_files[chunk_id] = row["file_path"]


def chunk_in_selection(scope: DocScope, chunk_id: str) -> bool:
    if chunk_id in scope.pool_id_set:
        return True
    return scope.chunk_docs.get(chunk_id) in scope.doc_ids


async def keep_edges_mentioned_by_the_selection(
    edges: list[dict[str, Any]], text_chunks: BaseKVStorage, scope: DocScope
) -> list[dict[str, Any]]:
    """Keep an edge only when a chunk of the selected documents names it.

    Run on local retrieval's edges before they are merged with global
    retrieval's, so a dropped edge takes no place in that merge (``scope_records``
    applies the same rule later, too late for the order). An edge of the
    sub-graph, or one whose ``source_id`` names a pool chunk, passes without
    a read; for the others the documents of their source chunks are read in
    one batch. A dropped edge is not replaced. Each edge carries its
    endpoints as ``src_tgt``.
    """

    def _known(edge: dict[str, Any]) -> bool:
        pair = tuple(sorted(edge["src_tgt"]))
        return pair in scope.sub_graph.relations or any(
            c in scope.pool_id_set for c in source_chunk_ids(edge)
        )

    unknown = [edge for edge in edges if not _known(edge)]
    await read_chunk_docs(
        text_chunks, scope, (c for edge in unknown for c in source_chunk_ids(edge))
    )
    unknown_ids = {id(edge) for edge in unknown}
    kept = [
        edge
        for edge in edges
        if id(edge) not in unknown_ids
        or any(chunk_in_selection(scope, c) for c in source_chunk_ids(edge))
    ]
    if len(kept) < len(edges):
        logger.info(
            f"doc_ids: dropped {len(edges) - len(kept)} of {len(edges)} relations "
            "no chunk of the selected documents names"
        )
    return kept


async def build_doc_scope(
    chunks_vdb: BaseVectorStorage,
    chunk_kg_refs: BaseKVStorage,
    searches: list[tuple[str | None, list[float] | None]],
    chunk_top_k: int,
    doc_ids: Collection[str],
) -> tuple[DocScope, list[list[dict[str, Any]]]]:
    """Search the selected documents' chunks and build the query's scope.

    Returns the scope and the per-search row lists (in ``searches`` order),
    so mix mode can take its vector chunks from the question's own search.
    Each search asks for ``POOL_WIDENING`` times ``chunk_top_k`` rows.
    """
    lists = await search_chunk_pool(
        chunks_vdb, searches, POOL_WIDENING * chunk_top_k, doc_ids
    )
    pool = round_robin_pool(lists)
    pool_ids = [row["id"] for row in pool]
    sub_graph = await build_sub_graph(chunk_kg_refs, pool_ids)
    scope = DocScope(frozenset(doc_ids), pool_ids, sub_graph)
    for row in pool:
        if row.get("file_path"):
            scope.chunk_files[row["id"]] = row["file_path"]
    logger.info(
        f"doc_ids: {len(pool_ids)} pool chunks, {len(sub_graph.entities)} entities, "
        f"{len(sub_graph.relations)} relations"
    )
    return scope, lists


def _record_key(record: dict[str, Any]) -> tuple[str, Any]:
    if "src_tgt" in record:
        return "relation", tuple(sorted(record["src_tgt"]))
    if "src_id" in record and "tgt_id" in record:
        return "relation", tuple(sorted((record["src_id"], record["tgt_id"])))
    return "entity", record.get("entity_name")


def _support(scope: DocScope, record: dict[str, Any]) -> list[str]:
    kind, key = _record_key(record)
    if kind == "relation":
        return scope.sub_graph.relations.get(key, [])
    return scope.sub_graph.entities.get(key, [])


async def scope_records(
    records: list[dict[str, Any]], text_chunks: BaseKVStorage, scope: DocScope
) -> list[dict[str, Any]]:
    """Copies of entity or relation records whose ``source_id`` and
    ``file_path`` name only chunks of the selected documents.

    The candidates are the record's ``source_id`` chunks, then the pool
    chunks that name it and its ``source_id`` misses (the list is capped at
    write time). A record left with no chunk is dropped. The originals are
    never changed.
    """
    candidates = []
    for record in records:
        ids = source_chunk_ids(record)
        # Forward support can give a re-created manual object chunks.
        # Remember its provenance before replacing source_id.
        if not ids:
            scope.source_less.add(_record_key(record))
        candidates.append(list(dict.fromkeys(ids + _support(scope, record))))
    await read_chunk_docs(text_chunks, scope, (c for cs in candidates for c in cs))
    scoped = []
    for record, chunk_ids in zip(records, candidates):
        kept = [c for c in chunk_ids if chunk_in_selection(scope, c)]
        if not kept:
            continue
        files = list(
            dict.fromkeys(scope.chunk_files[c] for c in kept if c in scope.chunk_files)
        )
        scoped.append(
            {
                **record,
                "source_id": GRAPH_FIELD_SEP.join(kept),
                "file_path": GRAPH_FIELD_SEP.join(files) or "unknown_source",
            }
        )
    if len(scoped) < len(records):
        logger.info(
            f"doc_ids: dropped {len(records) - len(scoped)} of {len(records)} "
            "records no chunk of the selected documents names"
        )
    return scoped


async def strict_sources(
    records: list[dict],
    scope: DocScope,
    chunks_vdb: BaseVectorStorage,
    query_embedding: list[float] | None,
) -> dict[tuple[str, Any], list[str]]:
    """Nearest selected chunks per sourced object, with stable source-order ties."""
    sources = {}
    # Include manual objects' forward support in the scores reused by VECTOR.
    all_ids = set()
    for record in records:
        key = _record_key(record)
        ids = source_chunk_ids(record)
        all_ids.update(ids)
        if key not in scope.source_less:
            sources[key] = ids
    if sources and query_embedding is not None:
        scope.chunk_scores = await score_vdb_ids(chunks_vdb, all_ids, query_embedding)
    scores = scope.chunk_scores or {}
    for key, ids in sources.items():
        # Missing vectors follow scored chunks, preserving candidate order.
        ids.sort(key=lambda cid: scores.get(cid, -float("inf")), reverse=True)
        sources[key] = ids[:STRICT_CHUNKS_PER_OBJECT]
    return sources


def strict_records(
    records: list[dict],
    sources: dict,
    evidence: dict,
) -> tuple[list[dict], list[dict]]:
    """Split scoped copies into prompt records and chunk-only candidates."""
    kept, omitted = [], []
    for record in records:
        key = _record_key(record)
        if key not in sources:  # source-less before forward support was added
            kept.append(record)
            continue
        matches = [
            item
            for cid in sources[key]
            for item in evidence[cid, key]
            if item.get("description")
        ]
        if not matches:
            omitted.append(record)
            continue
        record["description"] = "\n".join(
            dict.fromkeys(m["description"] for m in matches)
        )
        if key[0] == "entity":
            record["entity_type"] = matches[0]["entity_type"]
        else:
            record["keywords"] = ", ".join(
                dict.fromkeys(m["keywords"] for m in matches if m.get("keywords"))
            )
        kept.append(record)
    return kept, omitted


def drop_chunks_outside(
    chunks: list[dict[str, Any]], scope: DocScope
) -> list[dict[str, Any]]:
    """The final check on the merged chunks: one outside the selection is a
    defect upstream, dropped and logged as an error, never sent."""
    outside = [
        c.get("chunk_id")
        for c in chunks
        if not chunk_in_selection(scope, c.get("chunk_id"))
    ]
    if not outside:
        return chunks
    logger.error(
        f"doc_ids: {len(outside)} merged chunk(s) outside the selected documents, "
        f"dropped: {outside[:5]}"
    )
    return [c for c in chunks if chunk_in_selection(scope, c.get("chunk_id"))]
