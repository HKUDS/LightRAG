#!/usr/bin/env python3
"""Offline extraction quality scorer for exported LightRAG knowledge graphs.

Compares one or more ``lightrag-export-graph --format jsonl`` files against a
hand-labelled gold JSON file of entities (optional type and aliases) and
undirected relations. Calls no LLM, embedding service, API server, or storage
backend, and uses only the Python standard library plus LightRAG constants.

Usage:
    python -m lightrag.evaluation.extraction_quality --gold gold.json graph.jsonl
    python -m lightrag.evaluation.extraction_quality --gold gold.json \
        baseline=run1/graph.jsonl candidate=run2/graph.jsonl \
        --min entities.f1=0.7

Exit codes:
    0: scoring succeeded and all ``--min`` gates passed
    1: scoring succeeded but at least one ``--min`` gate failed
    2: invalid CLI arguments or malformed input

See ``docs/ExtractionQualityEval.md`` for the gold schema and report format.
"""

from __future__ import annotations

import argparse
import codecs
import difflib
import json
import math
import re
import sys
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from lightrag.constants import (
    GRAPH_FIELD_SEP,
    SOURCE_IDS_LIMIT_METHOD_FIFO,
    SOURCE_IDS_LIMIT_METHOD_KEEP,
)

EXPORT_FORMAT_NAME = "lightrag-graph"
EXPORT_FORMAT_VERSION = 1

MATCH_MODES = ("normalized", "exact")
DEFAULT_NEAR_MISS_THRESHOLD = 0.75

VALID_GATE_METRICS = frozenset(
    {
        "entities.precision",
        "entities.recall",
        "entities.f1",
        "entities.type_accuracy",
        "relations.precision",
        "relations.recall",
        "relations.f1",
    }
)

# Apostrophe-like characters folded to ASCII "'" in normalized mode.
_APOSTROPHE_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",  # LEFT SINGLE QUOTATION MARK
        "\u2019": "'",  # RIGHT SINGLE QUOTATION MARK
        "\u201b": "'",  # SINGLE HIGH-REVERSED-9 QUOTATION MARK
        "\u02bc": "'",  # MODIFIER LETTER APOSTROPHE
        "\u2032": "'",  # PRIME
        "\uff07": "'",  # FULLWIDTH APOSTROPHE
        "`": "'",
        "\u00b4": "'",  # ACUTE ACCENT
    }
)

# Decorative / enclosing quotation marks stripped in normalized mode.
_QUOTE_STRIP_TRANSLATION = str.maketrans(
    {
        '"': None,
        "\u201c": None,  # LEFT DOUBLE QUOTATION MARK
        "\u201d": None,  # RIGHT DOUBLE QUOTATION MARK
        "\u201e": None,  # DOUBLE LOW-9 QUOTATION MARK
        "\u201f": None,  # DOUBLE HIGH-REVERSED-9 QUOTATION MARK
        "\u00ab": None,  # LEFT-POINTING DOUBLE ANGLE QUOTATION MARK
        "\u00bb": None,  # RIGHT-POINTING DOUBLE ANGLE QUOTATION MARK
        "\u300c": None,  # LEFT CORNER BRACKET
        "\u300d": None,  # RIGHT CORNER BRACKET
        "\u300e": None,  # LEFT WHITE CORNER BRACKET
        "\u300f": None,  # RIGHT WHITE CORNER BRACKET
        "\u300a": None,  # LEFT DOUBLE ANGLE BRACKET
        "\u300b": None,  # RIGHT DOUBLE ANGLE BRACKET
    }
)

_WHITESPACE_RE = re.compile(r"\s+")

# Truncation markers appended by LightRAG when file_path lists hit their cap.
_FILE_PATH_PLACEHOLDER = re.compile(
    rf"^\.\.\..+\.\.\.\(({SOURCE_IDS_LIMIT_METHOD_KEEP}|{SOURCE_IDS_LIMIT_METHOD_FIFO})"
    r"( Old| \d+/\d+)?\)$"
)


class ExtractionQualityError(ValueError):
    """Raised when a gold file, graph export, or option value is invalid."""


@dataclass(frozen=True)
class GoldEntity:
    name: str
    entity_type: str | None = None
    aliases: tuple[str, ...] = ()


@dataclass(frozen=True)
class GoldRelation:
    source: str
    target: str


@dataclass(frozen=True)
class GoldSet:
    entities: tuple[GoldEntity, ...]
    relations: tuple[GoldRelation, ...]
    files: tuple[str, ...] | None = None
    path: str | None = None


@dataclass(frozen=True)
class GraphNode:
    node_id: str
    entity_type: str | None
    file_paths: tuple[str, ...]


@dataclass(frozen=True)
class GraphEdge:
    source: str
    target: str
    file_paths: tuple[str, ...]


@dataclass(frozen=True)
class ExportedGraph:
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    header: dict[str, Any]
    path: str | None = None


# --------------------------------------------------------------------------
# Normalization helpers
# --------------------------------------------------------------------------


def _fold_dashes(text: str) -> str:
    return "".join(
        "-" if (unicodedata.category(ch) == "Pd" or ch == "\u2212") else ch
        for ch in text
    )


def _strip_outer_single_quotes(text: str) -> str:
    stripped = text.strip()
    while len(stripped) >= 2 and stripped[0] == "'" and stripped[-1] == "'":
        inner = stripped[1:-1].strip()
        if not inner:
            break
        stripped = inner
    return stripped


def normalize_name(text: str, *, mode: str = "normalized") -> str:
    """Normalize an entity name or type according to ``mode``.

    In ``normalized`` mode applies NFKC, Unicode dash/hyphen folding to ASCII
    ``-``, apostrophe folding and decorative/outer quote stripping,
    ``casefold()``, and whitespace collapsing. In ``exact`` mode returns
    ``text`` unchanged.
    """
    if mode not in MATCH_MODES:
        raise ExtractionQualityError(
            f"unknown match mode {mode!r}; expected one of {', '.join(MATCH_MODES)}"
        )
    if mode == "exact":
        return text
    value = unicodedata.normalize("NFKC", text)
    value = _fold_dashes(value)
    value = value.translate(_APOSTROPHE_TRANSLATION)
    value = value.translate(_QUOTE_STRIP_TRANSLATION)
    value = _strip_outer_single_quotes(value)
    value = value.casefold()
    return _WHITESPACE_RE.sub(" ", value).strip()


def _normalize_path_token(raw: str) -> str:
    cleaned = raw.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned


def _split_file_paths(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, str) or not raw.strip():
        return ()
    parts: list[str] = []
    for item in raw.split(GRAPH_FIELD_SEP):
        part = item.strip()
        if not part or part == "unknown_source" or _FILE_PATH_PLACEHOLDER.match(part):
            continue
        parts.append(part)
    return tuple(parts)


def _path_matches_scope(record_path: str, scope_entry: str) -> bool:
    record_norm = _normalize_path_token(record_path)
    scope_norm = _normalize_path_token(scope_entry)
    if not record_norm or not scope_norm:
        return False
    if record_norm == scope_norm:
        return True
    if "/" not in scope_norm:
        return record_norm.rsplit("/", 1)[-1] == scope_norm
    return record_norm.endswith("/" + scope_norm)


def _record_in_scope(record_paths: Sequence[str], scope_files: Sequence[str]) -> bool:
    return any(
        _path_matches_scope(rec, scope) for rec in record_paths for scope in scope_files
    )


def _reject_non_finite(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant {token!r}")


def _non_empty_string(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ExtractionQualityError(f"{label} must be a non-empty string")
    return value


def _rounded(value: float | None) -> float | None:
    return None if value is None else round(value, 6)


def _prf(matched: int, extracted: int, gold: int) -> dict[str, Any]:
    precision = matched / extracted if extracted > 0 else 0.0
    recall = matched / gold if gold > 0 else 0.0
    f1 = (
        2.0 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": _rounded(precision),
        "recall": _rounded(recall),
        "f1": _rounded(f1),
        "matched": matched,
        "extracted": extracted,
        "gold": gold,
    }


# --------------------------------------------------------------------------
# Loaders
# --------------------------------------------------------------------------


def load_gold(path: str | Path) -> GoldSet:
    """Load and validate a hand-labelled gold entity/relation JSON file."""
    source = str(path)
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ExtractionQualityError(f"{source}: cannot read gold file: {exc}") from exc

    try:
        payload = json.loads(text, parse_constant=_reject_non_finite)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ExtractionQualityError(
            f"{source}: gold file is not valid JSON: {exc}"
        ) from exc

    if not isinstance(payload, dict):
        raise ExtractionQualityError(f"{source}: gold file must be a JSON object")

    raw_files = payload.get("files")
    scope_files: tuple[str, ...] | None = None
    if raw_files is not None:
        if not isinstance(raw_files, list) or not raw_files:
            raise ExtractionQualityError(
                f"{source}: 'files' must be a non-empty list of strings"
            )
        scope_files = tuple(
            _non_empty_string(item, f"{source}: files[{idx}]")
            for idx, item in enumerate(raw_files, start=1)
        )

    raw_entities = payload.get("entities")
    if not isinstance(raw_entities, list):
        raise ExtractionQualityError(
            f"{source}: gold file must contain an 'entities' list"
        )

    entities: list[GoldEntity] = []
    for idx, item in enumerate(raw_entities, start=1):
        label = f"{source}: entities[{idx}]"
        if isinstance(item, str):
            name = _non_empty_string(item, label)
            entities.append(GoldEntity(name=name))
            continue
        if not isinstance(item, dict):
            raise ExtractionQualityError(f"{label} must be an object or string")
        name = _non_empty_string(item.get("name"), f"{label}.name")
        raw_type = item.get("type")
        entity_type: str | None = None
        if raw_type is not None:
            entity_type = _non_empty_string(raw_type, f"{label}.type")
        raw_aliases = item.get("aliases")
        aliases: tuple[str, ...] = ()
        if raw_aliases is not None:
            if not isinstance(raw_aliases, list):
                raise ExtractionQualityError(
                    f"{label}.aliases must be a list of strings"
                )
            aliases = tuple(
                _non_empty_string(alias, f"{label}.aliases[{a_idx}]")
                for a_idx, alias in enumerate(raw_aliases, start=1)
            )
        entities.append(GoldEntity(name=name, entity_type=entity_type, aliases=aliases))

    raw_relations = payload.get("relations", [])
    if not isinstance(raw_relations, list):
        raise ExtractionQualityError(f"{source}: 'relations' must be a list")

    relations: list[GoldRelation] = []
    for idx, item in enumerate(raw_relations, start=1):
        label = f"{source}: relations[{idx}]"
        if isinstance(item, dict):
            src = _non_empty_string(item.get("source"), f"{label}.source")
            tgt = _non_empty_string(item.get("target"), f"{label}.target")
        elif isinstance(item, list) and len(item) == 2:
            src = _non_empty_string(item[0], f"{label}[0]")
            tgt = _non_empty_string(item[1], f"{label}[1]")
        else:
            raise ExtractionQualityError(
                f"{label} must be an object with 'source'/'target' or a 2-element list"
            )
        relations.append(GoldRelation(source=src, target=tgt))

    return GoldSet(
        entities=tuple(entities),
        relations=tuple(relations),
        files=scope_files,
        path=source,
    )


def load_graph_jsonl(path: str | Path) -> ExportedGraph:
    """Load and validate a ``graph.jsonl`` file written by ``lightrag-export-graph``."""
    source = str(path)
    header: dict[str, Any] | None = None
    nodes: list[GraphNode] = []
    seen_node_ids: set[str] = set()
    edges: list[GraphEdge] = []

    try:
        stream = open(path, "rb")
    except OSError as exc:
        raise ExtractionQualityError(
            f"{source}: cannot read graph file: {exc}"
        ) from exc

    with stream:
        for lineno, raw_line in enumerate(stream, start=1):
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                raise ExtractionQualityError(
                    f"{source}:{lineno}: not valid UTF-8 text"
                ) from None
            if not line.strip():
                continue
            try:
                record = json.loads(line, parse_constant=_reject_non_finite)
            except (json.JSONDecodeError, ValueError) as exc:
                raise ExtractionQualityError(
                    f"{source}:{lineno}: invalid JSON: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ExtractionQualityError(
                    f"{source}:{lineno}: record must be a JSON object"
                )

            if header is None:
                if record.get("type") != "header":
                    raise ExtractionQualityError(
                        f"{source}:{lineno}: first record must be a header"
                    )
                if record.get("format") != EXPORT_FORMAT_NAME:
                    raise ExtractionQualityError(
                        f"{source}:{lineno}: unsupported format "
                        f"{record.get('format')!r} (expected {EXPORT_FORMAT_NAME!r})"
                    )
                if record.get("version") != EXPORT_FORMAT_VERSION:
                    raise ExtractionQualityError(
                        f"{source}:{lineno}: unsupported version "
                        f"{record.get('version')!r} (expected {EXPORT_FORMAT_VERSION})"
                    )
                header = record
                continue

            kind = record.get("type")
            if kind == "node":
                node_id = _non_empty_string(
                    record.get("id"), f"{source}:{lineno}: node id"
                )
                props = record.get("properties", {})
                if not isinstance(props, dict):
                    raise ExtractionQualityError(
                        f"{source}:{lineno}: node properties must be an object"
                    )
                if node_id in seen_node_ids:
                    continue
                seen_node_ids.add(node_id)
                raw_type = props.get("entity_type")
                entity_type = (
                    raw_type if isinstance(raw_type, str) and raw_type.strip() else None
                )
                nodes.append(
                    GraphNode(
                        node_id=node_id,
                        entity_type=entity_type,
                        file_paths=_split_file_paths(props.get("file_path")),
                    )
                )
            elif kind == "edge":
                edge_source = _non_empty_string(
                    record.get("source"), f"{source}:{lineno}: edge source"
                )
                edge_target = _non_empty_string(
                    record.get("target"), f"{source}:{lineno}: edge target"
                )
                props = record.get("properties", {})
                if not isinstance(props, dict):
                    raise ExtractionQualityError(
                        f"{source}:{lineno}: edge properties must be an object"
                    )
                edges.append(
                    GraphEdge(
                        source=edge_source,
                        target=edge_target,
                        file_paths=_split_file_paths(props.get("file_path")),
                    )
                )
            elif kind == "header":
                raise ExtractionQualityError(
                    f"{source}:{lineno}: unexpected second header record"
                )
            else:
                raise ExtractionQualityError(
                    f"{source}:{lineno}: unknown record type {kind!r}"
                )

    if header is None:
        raise ExtractionQualityError(f"{source}: empty graph file (missing header)")

    return ExportedGraph(
        nodes=tuple(nodes),
        edges=tuple(edges),
        header=header,
        path=source,
    )


# --------------------------------------------------------------------------
# Scoring core
# --------------------------------------------------------------------------


def _build_gold_index(
    gold: GoldSet, match_mode: str
) -> tuple[
    dict[str, GoldEntity],
    dict[str, str],
    dict[tuple[str, str], tuple[str, str]],
]:
    """Validate gold uniqueness under ``match_mode`` and build lookup tables."""
    gold_by_name: dict[str, GoldEntity] = {}
    key_to_gold: dict[str, str] = {}

    for entity in gold.entities:
        canonical_key = normalize_name(entity.name, mode=match_mode)
        if not canonical_key:
            raise ExtractionQualityError(
                f"gold entity {entity.name!r} normalizes to an empty string"
            )
        if canonical_key in key_to_gold:
            raise ExtractionQualityError(
                f"gold entity {entity.name!r} collides with "
                f"{key_to_gold[canonical_key]!r} under match mode {match_mode!r}"
            )
        gold_by_name[entity.name] = entity
        key_to_gold[canonical_key] = entity.name

        for alias in entity.aliases:
            alias_key = normalize_name(alias, mode=match_mode)
            if not alias_key:
                raise ExtractionQualityError(
                    f"alias {alias!r} of gold entity {entity.name!r} normalizes "
                    "to an empty string"
                )
            existing = key_to_gold.get(alias_key)
            if existing is not None and existing != entity.name:
                raise ExtractionQualityError(
                    f"alias {alias!r} of gold entity {entity.name!r} collides "
                    f"with {existing!r} under match mode {match_mode!r}"
                )
            key_to_gold[alias_key] = entity.name

    gold_relations: dict[tuple[str, str], tuple[str, str]] = {}
    for rel in gold.relations:
        src_key = normalize_name(rel.source, mode=match_mode)
        tgt_key = normalize_name(rel.target, mode=match_mode)
        if not src_key or not tgt_key:
            raise ExtractionQualityError(
                f"gold relation ({rel.source!r}, {rel.target!r}) has an endpoint "
                "that normalizes to an empty string"
            )
        if gold.entities:
            if src_key not in key_to_gold:
                raise ExtractionQualityError(
                    f"gold relation endpoint {rel.source!r} does not match any "
                    "gold entity or alias"
                )
            if tgt_key not in key_to_gold:
                raise ExtractionQualityError(
                    f"gold relation endpoint {rel.target!r} does not match any "
                    "gold entity or alias"
                )
            resolved_src = key_to_gold[src_key]
            resolved_tgt = key_to_gold[tgt_key]
        else:
            resolved_src = src_key
            resolved_tgt = tgt_key

        if resolved_src == resolved_tgt:
            raise ExtractionQualityError(
                f"gold relation ({rel.source!r}, {rel.target!r}) resolves to a "
                "self-loop on the same entity"
            )
        pair = (
            (resolved_src, resolved_tgt)
            if resolved_src < resolved_tgt
            else (resolved_tgt, resolved_src)
        )
        if pair in gold_relations:
            raise ExtractionQualityError(
                f"duplicate undirected gold relation ({rel.source!r}, {rel.target!r})"
            )
        gold_relations[pair] = (resolved_src, resolved_tgt)

    return gold_by_name, key_to_gold, gold_relations


def _find_near_misses(
    missed_entities: Sequence[GoldEntity],
    spurious_nodes: Sequence[str],
    threshold: float,
) -> list[dict[str, Any]]:
    if not missed_entities or not spurious_nodes:
        return []
    spurious_norm = [
        (node_id, normalize_name(node_id, mode="normalized"))
        for node_id in spurious_nodes
    ]
    findings: list[dict[str, Any]] = []
    for entity in missed_entities:
        forms = (entity.name, *entity.aliases)
        forms_norm = [(form, normalize_name(form, mode="normalized")) for form in forms]
        best_ratio = 0.0
        best_candidate: str | None = None
        best_form: str | None = None
        for node_id, node_key in spurious_norm:
            if not node_key:
                continue
            for form, form_key in forms_norm:
                if not form_key:
                    continue
                ratio = difflib.SequenceMatcher(None, form_key, node_key).ratio()
                if ratio > best_ratio or (
                    ratio == best_ratio
                    and best_candidate is not None
                    and node_id < best_candidate
                ):
                    best_ratio = ratio
                    best_candidate = node_id
                    best_form = form
        if best_candidate is not None and best_ratio >= threshold:
            entry: dict[str, Any] = {
                "gold": entity.name,
                "candidate": best_candidate,
                "similarity": round(best_ratio, 4),
            }
            if best_form != entity.name:
                entry["matched_alias"] = best_form
            findings.append(entry)
    findings.sort(
        key=lambda item: (-item["similarity"], item["gold"], item["candidate"])
    )
    return findings


def _scope_graph(
    graph: ExportedGraph, scope_files: Sequence[str] | None
) -> tuple[list[GraphNode], list[GraphEdge]]:
    if not scope_files:
        return list(graph.nodes), list(graph.edges)
    scoped_nodes = [
        node for node in graph.nodes if _record_in_scope(node.file_paths, scope_files)
    ]
    scoped_node_ids = {node.node_id for node in scoped_nodes}
    scoped_edges = [
        edge
        for edge in graph.edges
        if (
            _record_in_scope(edge.file_paths, scope_files)
            if edge.file_paths
            else (edge.source in scoped_node_ids and edge.target in scoped_node_ids)
        )
    ]
    return scoped_nodes, scoped_edges


def evaluate_graph(
    graph: ExportedGraph,
    gold: GoldSet,
    *,
    match_mode: str = "normalized",
    files: Sequence[str] | None = None,
    near_miss_threshold: float = DEFAULT_NEAR_MISS_THRESHOLD,
) -> dict[str, Any]:
    """Score one exported graph against a gold set and return a structured report."""
    if match_mode not in MATCH_MODES:
        raise ExtractionQualityError(
            f"unknown match mode {match_mode!r}; expected one of {', '.join(MATCH_MODES)}"
        )
    if (
        isinstance(near_miss_threshold, bool)
        or not isinstance(near_miss_threshold, (int, float))
        or not math.isfinite(near_miss_threshold)
        or not (0.0 <= float(near_miss_threshold) <= 1.0)
    ):
        raise ExtractionQualityError(
            "near_miss_threshold must be a finite number between 0.0 and 1.0"
        )

    effective_files: tuple[str, ...] | None = None
    if files is not None:
        if len(files) == 0:
            raise ExtractionQualityError("files filter cannot be empty")
        effective_files = tuple(
            _non_empty_string(item, f"files[{idx}]")
            for idx, item in enumerate(files, start=1)
        )
    elif gold.files is not None:
        effective_files = gold.files

    gold_by_name, key_to_gold, gold_relations = _build_gold_index(gold, match_mode)
    scoped_nodes, scoped_edges = _scope_graph(graph, effective_files)

    # Resolve exported nodes against gold entities.
    matched_nodes_by_gold: dict[str, list[GraphNode]] = {}
    node_to_gold: dict[str, str] = {}
    spurious_nodes: list[str] = []

    for node in scoped_nodes:
        key = normalize_name(node.node_id, mode=match_mode)
        gold_name = key_to_gold.get(key)
        if gold_name is not None:
            node_to_gold[node.node_id] = gold_name
            matched_nodes_by_gold.setdefault(gold_name, []).append(node)
        else:
            spurious_nodes.append(node.node_id)

    matched_gold_names = sorted(matched_nodes_by_gold)
    missed_gold_entities = [
        entity for entity in gold.entities if entity.name not in matched_nodes_by_gold
    ]
    missed_entity_names = sorted(entity.name for entity in missed_gold_entities)
    spurious_nodes_sorted = sorted(spurious_nodes)

    duplicate_groups = [
        {
            "gold": gold_name,
            "nodes": [node.node_id for node in group],
            "extra_count": len(group) - 1,
        }
        for gold_name, group in sorted(matched_nodes_by_gold.items())
        if len(group) > 1
    ]
    duplicate_node_count = sum(group["extra_count"] for group in duplicate_groups)

    # Entity-type accuracy across matched gold entities that specify a gold type.
    typed_matched = 0
    type_correct = 0
    type_mismatches: list[dict[str, Any]] = []
    type_correct_entities: list[str] = []
    type_incorrect_entities: dict[str, dict[str, Any]] = {}

    for gold_name in matched_gold_names:
        gold_entity = gold_by_name[gold_name]
        if gold_entity.entity_type is None:
            continue
        typed_matched += 1
        expected_key = normalize_name(gold_entity.entity_type, mode=match_mode)
        nodes_for_gold = matched_nodes_by_gold[gold_name]
        actual_types = [node.entity_type or "" for node in nodes_for_gold]
        all_match = all(
            node.entity_type is not None
            and normalize_name(node.entity_type, mode=match_mode) == expected_key
            for node in nodes_for_gold
        )
        if all_match:
            type_correct += 1
            type_correct_entities.append(gold_name)
        else:
            mismatch = {
                "gold": gold_name,
                "expected_type": gold_entity.entity_type,
                "actual_types": sorted(set(actual_types)),
                "nodes": [
                    {"id": node.node_id, "type": node.entity_type}
                    for node in nodes_for_gold
                ],
            }
            type_mismatches.append(mismatch)
            type_incorrect_entities[gold_name] = mismatch

    type_accuracy = (
        _rounded(type_correct / typed_matched) if typed_matched > 0 else None
    )

    # Resolve exported edges through the entity mapping as undirected pairs.
    def _resolve_endpoint(raw_endpoint: str) -> tuple[bool, str]:
        if raw_endpoint in node_to_gold:
            return True, node_to_gold[raw_endpoint]
        key = normalize_name(raw_endpoint, mode=match_mode)
        if key in key_to_gold:
            return True, key_to_gold[key]
        return False, key

    extracted_gold_pairs: set[tuple[str, str]] = set()
    spurious_rel_by_key: dict[tuple[str, str], tuple[str, str]] = {}
    seen_raw_undirected_edges: set[tuple[str, str]] = set()

    for edge in scoped_edges:
        raw_pair = (
            (edge.source, edge.target)
            if edge.source <= edge.target
            else (edge.target, edge.source)
        )
        if raw_pair in seen_raw_undirected_edges:
            continue
        seen_raw_undirected_edges.add(raw_pair)

        src_is_gold, src_resolved = _resolve_endpoint(edge.source)
        tgt_is_gold, tgt_resolved = _resolve_endpoint(edge.target)

        if src_is_gold and tgt_is_gold and src_resolved != tgt_resolved:
            pair = (
                (src_resolved, tgt_resolved)
                if src_resolved < tgt_resolved
                else (tgt_resolved, src_resolved)
            )
            if pair in gold_relations:
                extracted_gold_pairs.add(pair)
                continue
            spurious_rel_by_key.setdefault(pair, (edge.source, edge.target))
        else:
            key_pair = (
                (src_resolved, tgt_resolved)
                if src_resolved <= tgt_resolved
                else (tgt_resolved, src_resolved)
            )
            spurious_rel_by_key.setdefault(key_pair, (edge.source, edge.target))

    matched_relation_pairs = sorted(extracted_gold_pairs)
    missed_relation_pairs = sorted(set(gold_relations) - extracted_gold_pairs)
    spurious_relations = sorted([list(pair) for pair in spurious_rel_by_key.values()])

    entity_metrics = _prf(
        matched=len(matched_gold_names),
        extracted=len(scoped_nodes),
        gold=len(gold.entities),
    )
    entity_metrics["duplicate_nodes"] = duplicate_node_count
    entity_metrics["duplicate_groups"] = len(duplicate_groups)
    entity_metrics["spurious"] = len(spurious_nodes_sorted)
    entity_metrics["missed"] = len(missed_entity_names)
    entity_metrics["type_accuracy"] = type_accuracy
    entity_metrics["type_correct"] = type_correct
    entity_metrics["type_evaluated"] = typed_matched

    extracted_rel_count = len(matched_relation_pairs) + len(spurious_relations)
    relation_metrics = _prf(
        matched=len(matched_relation_pairs),
        extracted=extracted_rel_count,
        gold=len(gold_relations),
    )
    relation_metrics["spurious"] = len(spurious_relations)
    relation_metrics["missed"] = len(missed_relation_pairs)

    near_misses = _find_near_misses(
        missed_gold_entities, spurious_nodes_sorted, float(near_miss_threshold)
    )

    return {
        "graph_path": graph.path,
        "scope": {
            "files": list(effective_files) if effective_files is not None else None,
            "total_nodes": len(graph.nodes),
            "scoped_nodes": len(scoped_nodes),
            "total_edges": len(graph.edges),
            "scoped_edges": len(scoped_edges),
        },
        "entities": entity_metrics,
        "relations": relation_metrics,
        "diagnostics": {
            "missed_entities": missed_entity_names,
            "spurious_entities": spurious_nodes_sorted,
            "duplicate_groups": duplicate_groups,
            "type_mismatches": type_mismatches,
            "near_misses": near_misses,
            "missed_relations": [
                list(gold_relations[pair]) for pair in missed_relation_pairs
            ],
            "spurious_relations": spurious_relations,
        },
        "_state": {
            "matched_entities": set(matched_gold_names),
            "matched_relations": set(matched_relation_pairs),
            "relation_display": {
                pair: list(display) for pair, display in gold_relations.items()
            },
            "type_correct_entities": set(type_correct_entities),
            "type_incorrect_entities": type_incorrect_entities,
            "duplicate_groups": {
                group["gold"]: list(group["nodes"]) for group in duplicate_groups
            },
            "matched_nodes": {
                gold_name: [node.node_id for node in group]
                for gold_name, group in matched_nodes_by_gold.items()
            },
            "expected_types": {
                entity.name: entity.entity_type
                for entity in gold.entities
                if entity.entity_type is not None
            },
        },
    }


def _metric_value(run_result: Mapping[str, Any], metric_name: str) -> float | None:
    section, field_name = metric_name.split(".", 1)
    value = run_result[section][field_name]
    return None if value is None else float(value)


def _compare_to_baseline(
    baseline_label: str,
    baseline_result: Mapping[str, Any],
    candidate_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute metric deltas plus per-item regressions and improvements."""
    deltas: dict[str, dict[str, Any]] = {"entities": {}, "relations": {}}
    for section, fields in (
        (
            "entities",
            ("precision", "recall", "f1", "type_accuracy", "duplicate_nodes"),
        ),
        ("relations", ("precision", "recall", "f1")),
    ):
        for field_name in fields:
            b_val = baseline_result[section][field_name]
            c_val = candidate_result[section][field_name]
            if b_val is None or c_val is None:
                deltas[section][field_name] = None
            elif field_name == "duplicate_nodes":
                deltas[section][field_name] = int(c_val) - int(b_val)
            else:
                deltas[section][field_name] = _rounded(float(c_val) - float(b_val))

    b_state = baseline_result["_state"]
    c_state = candidate_result["_state"]
    rel_display = b_state["relation_display"]

    # Per-item regressions (right in baseline -> wrong/worse in candidate)
    reg_missed_entities = sorted(
        b_state["matched_entities"] - c_state["matched_entities"]
    )
    reg_broken_types = [
        {
            "gold": name,
            "expected_type": b_state["expected_types"][name],
            "candidate_types": c_state["type_incorrect_entities"][name]["actual_types"],
            "candidate_nodes": c_state["type_incorrect_entities"][name]["nodes"],
        }
        for name in sorted(
            b_state["type_correct_entities"] & set(c_state["type_incorrect_entities"])
        )
    ]
    reg_missed_relations = [
        rel_display[pair]
        for pair in sorted(b_state["matched_relations"] - c_state["matched_relations"])
    ]
    reg_new_duplicates = [
        {"gold": name, "nodes": c_state["duplicate_groups"][name]}
        for name in sorted(
            set(c_state["duplicate_groups"]) - set(b_state["duplicate_groups"])
        )
    ]

    # Per-item improvements (wrong in baseline -> right/better in candidate)
    imp_gained_entities = sorted(
        c_state["matched_entities"] - b_state["matched_entities"]
    )
    imp_fixed_types = [
        {
            "gold": name,
            "expected_type": b_state["expected_types"][name],
            "baseline_types": b_state["type_incorrect_entities"][name]["actual_types"],
        }
        for name in sorted(
            set(b_state["type_incorrect_entities"]) & c_state["type_correct_entities"]
        )
    ]
    imp_gained_relations = [
        rel_display[pair]
        for pair in sorted(c_state["matched_relations"] - b_state["matched_relations"])
    ]
    imp_resolved_duplicates = [
        {
            "gold": name,
            "baseline_nodes": b_state["duplicate_groups"][name],
            "candidate_nodes": c_state["matched_nodes"][name],
        }
        for name in sorted(
            (set(b_state["duplicate_groups"]) - set(c_state["duplicate_groups"]))
            & c_state["matched_entities"]
        )
    ]

    regression_count = (
        len(reg_missed_entities)
        + len(reg_broken_types)
        + len(reg_missed_relations)
        + len(reg_new_duplicates)
    )
    improvement_count = (
        len(imp_gained_entities)
        + len(imp_fixed_types)
        + len(imp_gained_relations)
        + len(imp_resolved_duplicates)
    )

    return {
        "baseline": baseline_label,
        "deltas": deltas,
        "regressions": {
            "count": regression_count,
            "missed_entities": reg_missed_entities,
            "broken_entity_types": reg_broken_types,
            "missed_relations": reg_missed_relations,
            "new_duplicate_groups": reg_new_duplicates,
        },
        "improvements": {
            "count": improvement_count,
            "gained_entities": imp_gained_entities,
            "fixed_entity_types": imp_fixed_types,
            "gained_relations": imp_gained_relations,
            "resolved_duplicate_groups": imp_resolved_duplicates,
        },
    }


def _normalize_thresholds(
    min_thresholds: Mapping[str, float] | None,
) -> dict[str, float]:
    if not min_thresholds:
        return {}
    normalized: dict[str, float] = {}
    for metric, threshold in min_thresholds.items():
        if metric not in VALID_GATE_METRICS:
            raise ExtractionQualityError(
                f"unknown threshold metric {metric!r}; expected one of "
                f"{', '.join(sorted(VALID_GATE_METRICS))}"
            )
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold)
            or not (0.0 <= float(threshold) <= 1.0)
        ):
            raise ExtractionQualityError(
                f"threshold for {metric!r} must be a finite number between 0.0 and 1.0"
            )
        normalized[metric] = float(threshold)
    return normalized


def _parse_graph_spec(
    spec: str | Path | tuple[str, str | Path],
) -> tuple[str | None, Path]:
    if isinstance(spec, tuple):
        if len(spec) != 2:
            raise ExtractionQualityError(
                f"graph spec tuple must be (label, path), got {spec!r}"
            )
        label = _non_empty_string(spec[0], "graph label")
        raw_path = str(spec[1])
        if not raw_path.strip():
            raise ExtractionQualityError("graph path must be non-empty")
        return label, Path(raw_path)

    if isinstance(spec, Path):
        return None, spec

    text = str(spec)
    if not text.strip():
        raise ExtractionQualityError("graph path must be non-empty")

    if "=" in text and not Path(text).exists():
        label_part, path_part = text.split("=", 1)
        if not label_part.strip() or not path_part.strip():
            raise ExtractionQualityError(
                f"invalid graph spec {text!r}; expected LABEL=PATH or PATH"
            )
        return label_part.strip(), Path(path_part.strip())

    return None, Path(text)


def _assign_labels(
    parsed_specs: Sequence[tuple[str | None, Path]],
) -> list[tuple[str, Path]]:
    seen: set[str] = set()
    labeled: list[tuple[str, Path]] = []
    for index, (explicit_label, path) in enumerate(parsed_specs, start=1):
        if explicit_label is not None:
            if explicit_label in seen:
                raise ExtractionQualityError(
                    f"duplicate graph label {explicit_label!r}"
                )
            seen.add(explicit_label)
            labeled.append((explicit_label, path))
            continue

        candidate = str(path)
        if candidate in seen:
            candidate = f"{candidate}#{index}"
        seen.add(candidate)
        labeled.append((candidate, path))
    return labeled


def _evaluate_gates(
    label: str,
    run_result: Mapping[str, Any],
    thresholds: Mapping[str, float],
) -> list[dict[str, Any]]:
    failures: list[dict[str, Any]] = []
    for metric, required in sorted(thresholds.items()):
        actual = _metric_value(run_result, metric)
        if actual is None:
            failures.append(
                {
                    "run": label,
                    "metric": metric,
                    "required": required,
                    "actual": None,
                    "reason": "metric_unavailable",
                }
            )
        elif round(actual, 6) < required:
            failures.append(
                {
                    "run": label,
                    "metric": metric,
                    "required": required,
                    "actual": _rounded(actual),
                    "reason": "below_threshold",
                }
            )
    return failures


def evaluate_runs(
    gold_path: str | Path,
    graph_specs: Sequence[str | Path | tuple[str, str | Path]],
    *,
    match_mode: str = "normalized",
    files: Sequence[str] | None = None,
    min_thresholds: Mapping[str, float] | None = None,
    near_miss_threshold: float = DEFAULT_NEAR_MISS_THRESHOLD,
) -> dict[str, Any]:
    """Score one or more graph exports against a gold file with optional A/B diff."""
    if not graph_specs:
        raise ExtractionQualityError("at least one graph.jsonl file is required")

    thresholds = _normalize_thresholds(min_thresholds)
    gold = load_gold(gold_path)
    labeled_specs = _assign_labels([_parse_graph_spec(spec) for spec in graph_specs])

    raw_runs: list[tuple[str, dict[str, Any]]] = []
    for label, path in labeled_specs:
        graph = load_graph_jsonl(path)
        result = evaluate_graph(
            graph,
            gold,
            match_mode=match_mode,
            files=files,
            near_miss_threshold=near_miss_threshold,
        )
        raw_runs.append((label, result))

    baseline_label, baseline_result = raw_runs[0]
    all_gate_failures: list[dict[str, Any]] = []
    runs_output: list[dict[str, Any]] = []

    for index, (label, result) in enumerate(raw_runs):
        gate_failures = _evaluate_gates(label, result, thresholds)
        all_gate_failures.extend(gate_failures)

        public_run = {k: v for k, v in result.items() if k != "_state"}
        public_run = {"label": label, **public_run}
        if index > 0:
            public_run["comparison_vs_baseline"] = _compare_to_baseline(
                baseline_label, baseline_result, result
            )
        public_run["gate_failures"] = gate_failures
        public_run["passed"] = not gate_failures
        runs_output.append(public_run)

    effective_scope = runs_output[0]["scope"]["files"]
    return {
        "gold_path": str(gold_path),
        "match_mode": match_mode,
        "scope_files": effective_scope,
        "thresholds": thresholds,
        "runs": runs_output,
        "gate_failures": all_gate_failures,
        "passed": not all_gate_failures,
    }


# --------------------------------------------------------------------------
# Formatting & CLI
# --------------------------------------------------------------------------


def _fmt_score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def _fmt_delta(value: float | int | None, *, is_int: bool = False) -> str:
    if value is None:
        return "n/a"
    if is_int:
        return f"{int(value):+d}"
    return f"{float(value):+.4f}"


def format_text_report(report: Mapping[str, Any]) -> str:
    """Render an evaluation report as readable plain text."""
    lines: list[str] = [
        "LightRAG Extraction Quality Evaluation",
        f"Gold: {report['gold_path']} | Match: {report['match_mode']}",
    ]
    if report.get("scope_files"):
        lines.append(f"Scope files: {', '.join(report['scope_files'])}")

    for run in report["runs"]:
        ent = run["entities"]
        rel = run["relations"]
        diag = run["diagnostics"]
        scope = run["scope"]

        lines.append("")
        lines.append(f"=== Run: {run['label']} ({run['graph_path']}) ===")
        lines.append(
            f"Graph scope: {scope['scoped_nodes']}/{scope['total_nodes']} nodes, "
            f"{scope['scoped_edges']}/{scope['total_edges']} edges"
        )
        lines.append(
            f"Entities : P={_fmt_score(ent['precision'])} "
            f"R={_fmt_score(ent['recall'])} F1={_fmt_score(ent['f1'])} "
            f"(matched={ent['matched']}/{ent['gold']}, extracted={ent['extracted']}, "
            f"duplicates={ent['duplicate_nodes']}, spurious={ent['spurious']})"
        )
        lines.append(
            f"Types    : accuracy={_fmt_score(ent['type_accuracy'])} "
            f"({ent['type_correct']}/{ent['type_evaluated']})"
        )
        lines.append(
            f"Relations: P={_fmt_score(rel['precision'])} "
            f"R={_fmt_score(rel['recall'])} F1={_fmt_score(rel['f1'])} "
            f"(matched={rel['matched']}/{rel['gold']}, extracted={rel['extracted']}, "
            f"spurious={rel['spurious']})"
        )

        if diag["duplicate_groups"]:
            lines.append("Duplicate node groups:")
            for group in diag["duplicate_groups"]:
                lines.append(f"  - {group['gold']} -> {', '.join(group['nodes'])}")
        if diag["missed_entities"]:
            lines.append(
                f"Missed entities ({len(diag['missed_entities'])}): "
                + ", ".join(diag["missed_entities"])
            )
        if diag["spurious_entities"]:
            lines.append(
                f"Spurious entities ({len(diag['spurious_entities'])}): "
                + ", ".join(diag["spurious_entities"])
            )
        if diag["type_mismatches"]:
            lines.append(f"Type mismatches ({len(diag['type_mismatches'])}):")
            for item in diag["type_mismatches"]:
                actual = ", ".join(t or "<missing>" for t in item["actual_types"])
                lines.append(
                    f"  - {item['gold']}: expected {item['expected_type']}, got {actual}"
                )
        if diag["near_misses"]:
            lines.append(f"Near misses ({len(diag['near_misses'])}):")
            for item in diag["near_misses"]:
                alias_note = (
                    f" via alias {item['matched_alias']!r}"
                    if "matched_alias" in item
                    else ""
                )
                lines.append(
                    f"  - {item['gold']}{alias_note} ~ {item['candidate']} "
                    f"(similarity={item['similarity']:.4f})"
                )
        if diag["missed_relations"]:
            formatted = [f"{a} -- {b}" for a, b in diag["missed_relations"]]
            lines.append(
                f"Missed relations ({len(formatted)}): " + "; ".join(formatted)
            )
        if diag["spurious_relations"]:
            formatted = [f"{a} -- {b}" for a, b in diag["spurious_relations"]]
            lines.append(
                f"Spurious relations ({len(formatted)}): " + "; ".join(formatted)
            )

        comp = run.get("comparison_vs_baseline")
        if comp:
            d_ent = comp["deltas"]["entities"]
            d_rel = comp["deltas"]["relations"]
            lines.append(f"--- Delta vs baseline ({comp['baseline']}) ---")
            lines.append(
                f"Entities : dP={_fmt_delta(d_ent['precision'])} "
                f"dR={_fmt_delta(d_ent['recall'])} dF1={_fmt_delta(d_ent['f1'])} "
                f"dType={_fmt_delta(d_ent['type_accuracy'])} "
                f"dDup={_fmt_delta(d_ent['duplicate_nodes'], is_int=True)}"
            )
            lines.append(
                f"Relations: dP={_fmt_delta(d_rel['precision'])} "
                f"dR={_fmt_delta(d_rel['recall'])} dF1={_fmt_delta(d_rel['f1'])}"
            )

            reg = comp["regressions"]
            lines.append(f"Regressions ({reg['count']}):")
            if reg["count"] == 0:
                lines.append("  (none)")
            else:
                for name in reg["missed_entities"]:
                    lines.append(f"  - missed entity: {name}")
                for item in reg["broken_entity_types"]:
                    actual = ", ".join(
                        t or "<missing>" for t in item["candidate_types"]
                    )
                    lines.append(
                        f"  - broken entity type: {item['gold']} "
                        f"(expected {item['expected_type']}, got {actual})"
                    )
                for src, tgt in reg["missed_relations"]:
                    lines.append(f"  - missed relation: {src} -- {tgt}")
                for group in reg["new_duplicate_groups"]:
                    lines.append(
                        f"  - new duplicate group: {group['gold']} -> "
                        f"{', '.join(group['nodes'])}"
                    )

            imp = comp["improvements"]
            lines.append(f"Improvements ({imp['count']}):")
            if imp["count"] == 0:
                lines.append("  (none)")
            else:
                for name in imp["gained_entities"]:
                    lines.append(f"  - gained entity: {name}")
                for item in imp["fixed_entity_types"]:
                    lines.append(
                        f"  - fixed entity type: {item['gold']} "
                        f"({item['expected_type']})"
                    )
                for src, tgt in imp["gained_relations"]:
                    lines.append(f"  - gained relation: {src} -- {tgt}")
                for group in imp["resolved_duplicate_groups"]:
                    lines.append(
                        f"  - resolved duplicate group: {group['gold']} "
                        f"({len(group['baseline_nodes'])} -> "
                        f"{len(group['candidate_nodes'])} node)"
                    )

    if report["gate_failures"]:
        lines.append("")
        lines.append("Gate failures:")
        for failure in report["gate_failures"]:
            actual = "n/a" if failure["actual"] is None else f"{failure['actual']:.4f}"
            lines.append(
                f"  - [{failure['run']}] {failure['metric']}={actual} "
                f"< {failure['required']:.4f} ({failure['reason']})"
            )

    return "\n".join(lines)


def _print_json_stdout(payload: Any) -> None:
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        utf8 = codecs.lookup(encoding).name == "utf-8"
    except LookupError:
        utf8 = False
    print(json.dumps(payload, indent=2, ensure_ascii=not utf8, allow_nan=False))


def _parse_min_gate(raw: str) -> tuple[str, float]:
    if "=" not in raw:
        raise ExtractionQualityError(f"--min expects METRIC=THRESHOLD, got {raw!r}")
    metric, value_str = raw.split("=", 1)
    metric = metric.strip()
    if metric not in VALID_GATE_METRICS:
        raise ExtractionQualityError(
            f"unknown --min metric {metric!r}; expected one of "
            f"{', '.join(sorted(VALID_GATE_METRICS))}"
        )
    try:
        threshold = float(value_str.strip())
    except ValueError:
        raise ExtractionQualityError(
            f"--min threshold for {metric!r} must be a number, got {value_str!r}"
        ) from None
    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ExtractionQualityError(
            f"--min threshold for {metric!r} must be between 0.0 and 1.0"
        )
    return metric, threshold


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lightrag.evaluation.extraction_quality",
        description=(
            "Score one or more exported LightRAG graph.jsonl files against a "
            "gold entity/relation set offline."
        ),
    )
    parser.add_argument(
        "--gold",
        "-g",
        required=True,
        help="Path to the hand-labelled gold JSON file.",
    )
    parser.add_argument(
        "graphs",
        nargs="+",
        metavar="[LABEL=]GRAPH_JSONL",
        help=(
            "One or more graph.jsonl exports to score. Multiple graphs are "
            "compared against the first (baseline) with metric deltas and "
            "per-item regressions/improvements."
        ),
    )
    parser.add_argument(
        "--match",
        choices=MATCH_MODES,
        default="normalized",
        help="Entity/type matching mode (default: normalized; 'exact' disables normalization).",
    )
    parser.add_argument(
        "--file",
        dest="files",
        action="append",
        default=None,
        metavar="PATH",
        help=(
            "Restrict scoring to exported records from PATH (repeatable; "
            "overrides any 'files' list in the gold file)."
        ),
    )
    parser.add_argument(
        "--min",
        dest="min_gates",
        action="append",
        default=[],
        metavar="METRIC=THRESHOLD",
        help=(
            "Minimum score gate (exit 1 on failure); repeatable, e.g. "
            "entities.f1=0.7. Valid metrics: " + ", ".join(sorted(VALID_GATE_METRICS))
        ),
    )
    parser.add_argument(
        "--near-miss-threshold",
        type=float,
        default=DEFAULT_NEAR_MISS_THRESHOLD,
        help=(
            "Similarity threshold in [0.0, 1.0] for reporting spelling near "
            f"misses (default: {DEFAULT_NEAR_MISS_THRESHOLD})."
        ),
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="Emit the full evaluation report as JSON on stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point returning 0 (pass), 1 (gate failed), or 2 (invalid input)."""
    parser = _build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code
        return int(code) if isinstance(code, int) else 2

    try:
        thresholds: dict[str, float] = {}
        for item in args.min_gates:
            metric, threshold = _parse_min_gate(item)
            thresholds[metric] = threshold

        report = evaluate_runs(
            args.gold,
            args.graphs,
            match_mode=args.match,
            files=args.files,
            min_thresholds=thresholds,
            near_miss_threshold=args.near_miss_threshold,
        )
    except ExtractionQualityError as exc:
        print(f"Extraction quality evaluation failed: {exc}", file=sys.stderr)
        return 2

    if args.as_json:
        _print_json_stdout(report)
    else:
        print(format_text_report(report))

    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
