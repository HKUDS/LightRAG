"""Dry-run indexing estimates for raw text documents.

This module performs the local, deterministic part of the ingestion pipeline
(chunking and prompt rendering) without writing to any storage or invoking an
LLM/embedding model.  The public entry points are
:meth:`lightrag.LightRAG.aestimate_insert` and
:meth:`lightrag.LightRAG.estimate_insert`.
"""

from __future__ import annotations

import unicodedata
from typing import Any

from lightrag.base import (
    DocStatus,
    SourceConflict,
    SourceUnique,
)
from lightrag.chunk_schema import (
    format_heading_context,
    strip_internal_multimodal_markup_for_extraction,
)
from lightrag.chunker import (
    chunking_by_fixed_token,
    chunking_by_recursive_character,
)
from lightrag.chunker.recursive_character import normalize_r_separators
from lightrag.constants import (
    DEFAULT_MAX_SECTION_CONTEXT_TOKENS,
    DEFAULT_SUMMARY_LANGUAGE,
    PROCESS_OPTION_CHUNK_FIXED,
    PROCESS_OPTION_CHUNK_RECURSIVE,
)
from lightrag.operate import _truncate_section_context
from lightrag.parser.routing import (
    chunk_strategy_key,
    parse_process_options,
    resolve_chunk_options,
    sanitize_process_options,
    slim_chunk_options,
    validate_chunk_token_sizes,
    validate_process_options,
)
from lightrag.prompt import PROMPTS, resolve_entity_extraction_prompt_profile
from lightrag.utils import (
    compute_mdhash_id,
    enforce_chunk_token_limit_before_embedding,
    run_in_chunking_executor,
    strip_control_characters,
)
from lightrag.utils_pipeline import (
    build_chunks_dict_from_chunking_result,
    compute_text_content_hash,
    doc_status_field,
    get_existing_doc_by_content_hash,
    has_known_document_source,
    normalize_document_file_path,
    resolve_source_key_spellings,
)

ESTIMATE_SUPPORTED_STRATEGIES = ("fixed_token", "recursive_character")

ESTIMATE_NOTES = [
    "Token counts come from LightRAG's configured tokenizer and are an estimate "
    "of the provider's count, not an exact match.",
    "Output tokens and entity/relation embedding and summary calls depend on "
    "what the LLM returns and are not estimated.",
    "Only text documents and the deterministic local chunkers "
    "(fixed_token, recursive_character) are estimated.",
]


def _status_value(doc: Any) -> str:
    status = doc_status_field(doc, "status", "unknown")
    if isinstance(status, DocStatus):
        return status.value
    if hasattr(status, "value"):
        return str(status.value)
    return str(status or "unknown")


def _normalize_inputs(input: str | list[str]) -> list[str]:
    if isinstance(input, str):
        return [input]
    if isinstance(input, (list, tuple)):
        return list(input)
    raise TypeError("input must be a string or a list of strings")


def _normalize_file_paths(file_paths: str | list[str] | None, count: int) -> list[str]:
    if file_paths is None:
        return ["unknown_source"] * count
    if isinstance(file_paths, str):
        file_paths = [file_paths]
    else:
        file_paths = list(file_paths)
    if len(file_paths) != count:
        raise ValueError("Number of file paths must match the number of documents")
    normalized: list[str] = []
    for path in file_paths:
        value = path.strip() if isinstance(path, str) else ""
        if not value:
            value = "unknown_source"
        normalized.append(normalize_document_file_path(value))
    return normalized


def _broadcast_list(value: Any, count: int, name: str) -> list[Any]:
    if isinstance(value, (list, tuple)):
        values = list(value)
        if len(values) != count:
            raise ValueError(
                f"Number of {name} entries must match the number of documents"
            )
        return values
    return [value] * count


def _resolve_doc_process_options(value: Any) -> str:
    if value is None or str(value).strip() == "":
        raw = PROCESS_OPTION_CHUNK_FIXED
    else:
        raw = str(value)
    errors = validate_process_options(raw)
    if errors:
        raise ValueError("; ".join(errors))
    sanitized = sanitize_process_options(raw)
    if not sanitized:
        sanitized = PROCESS_OPTION_CHUNK_FIXED
    strategy = parse_process_options(sanitized).chunking
    if strategy not in (
        PROCESS_OPTION_CHUNK_FIXED,
        PROCESS_OPTION_CHUNK_RECURSIVE,
    ):
        raise ValueError(
            "estimate_insert only supports the deterministic local chunkers "
            "fixed_token ('F') and recursive_character ('R'); "
            f"process_options={value!r} selected an unsupported chunker"
        )
    return sanitized


def _resolve_chunk_options_for_estimate(
    rag: Any, process_options: str, supplied: Any
) -> dict[str, Any]:
    if supplied is not None:
        snapshot = slim_chunk_options(supplied, process_options)
    else:
        snapshot = resolve_chunk_options(
            rag.addon_params, process_options=process_options
        )
    validate_chunk_token_sizes(snapshot)
    return snapshot


def _chunk_document(
    rag: Any, content: str, process_options: str, chunk_options: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    strategy = chunk_strategy_key(process_options)
    resolved_chunk_size = int(
        chunk_options.get("chunk_token_size") or rag.chunk_token_size
    )
    if strategy == "recursive_character":
        r_opts = dict(chunk_options.get("recursive_character") or {})
        r_chunk_size = int(r_opts.pop("chunk_token_size", resolved_chunk_size))
        if "separators" in r_opts:
            bounded = normalize_r_separators(r_opts["separators"])
            if bounded:
                r_opts["separators"] = bounded
            else:
                r_opts.pop("separators")
        chunking_result = chunking_by_recursive_character(
            rag.tokenizer,
            content,
            r_chunk_size,
            **r_opts,
        )
    else:
        f_opts = dict(chunk_options.get("fixed_token") or {})
        f_chunk_size = int(f_opts.pop("chunk_token_size", resolved_chunk_size))
        chunking_result = chunking_by_fixed_token(
            rag.tokenizer,
            content,
            f_chunk_size,
            _emit_source_span=True,
            **f_opts,
        )

    if not isinstance(chunking_result, (list, tuple)):
        raise TypeError(
            "chunking_func must return a list or tuple of dicts, "
            f"got {type(chunking_result)}"
        )

    embedding_token_limit = getattr(rag, "embedding_token_limit", None)
    if embedding_token_limit is not None and embedding_token_limit <= 0:
        embedding_token_limit = None
    if embedding_token_limit is not None:
        chunking_result = enforce_chunk_token_limit_before_embedding(
            chunking_result,
            rag.tokenizer,
            embedding_token_limit,
            overlap_tokens=getattr(rag, "embedding_chunk_overlap_token_size", 0),
            source_content=content,
            embedding_func=getattr(rag, "embedding_func", None),
        )

    return chunking_result


def _prompt_config(rag: Any) -> dict[str, Any]:
    ensure = getattr(rag, "_ensure_addon_params_cache", None)
    if callable(ensure):
        ensure()
    return {
        "addon_params": dict(rag.addon_params),
        "_resolved_summary_language": getattr(rag, "_resolved_summary_language", None),
        "_entity_extraction_prompt_profile": getattr(
            rag, "_entity_extraction_prompt_profile", None
        ),
        "entity_extraction_use_json": getattr(rag, "entity_extraction_use_json", False),
        "entity_extract_max_records": getattr(rag, "entity_extract_max_records", None),
        "entity_extract_max_entities": getattr(
            rag, "entity_extract_max_entities", None
        ),
        "tokenizer": getattr(rag, "tokenizer", None),
    }


def _build_prompt_renderer(global_config: dict[str, Any]):
    use_json_extraction = global_config.get("entity_extraction_use_json", False)
    addon_params = global_config.get("addon_params") or {}
    language = global_config.get("_resolved_summary_language")
    if language is None:
        language = addon_params.get("language", DEFAULT_SUMMARY_LANGUAGE)
    prompt_profile = global_config.get("_entity_extraction_prompt_profile")
    if prompt_profile is None:
        prompt_profile = resolve_entity_extraction_prompt_profile(
            addon_params, use_json_extraction
        )
    entity_types_guidance = prompt_profile["entity_types_guidance"]
    max_total_records = global_config["entity_extract_max_records"]
    max_entity_records = global_config["entity_extract_max_entities"]

    if use_json_extraction:
        examples = "\n".join(prompt_profile["entity_extraction_json_examples"])
        context_base = dict(
            entity_types_guidance=entity_types_guidance,
            examples=examples,
            language=language,
            max_total_records=max_total_records,
            max_entity_records=max_entity_records,
        )
        system_prompt = PROMPTS["entity_extraction_json_system_prompt"].format(
            **context_base
        )
    else:
        examples = "\n".join(prompt_profile["entity_extraction_examples"])
        example_context_base = dict(
            tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
            completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
            entity_types_guidance=entity_types_guidance,
            language=language,
        )
        examples = examples.format(**example_context_base)
        context_base = dict(
            tuple_delimiter=PROMPTS["DEFAULT_TUPLE_DELIMITER"],
            completion_delimiter=PROMPTS["DEFAULT_COMPLETION_DELIMITER"],
            entity_types_guidance=entity_types_guidance,
            examples=examples,
            language=language,
            max_total_records=max_total_records,
            max_entity_records=max_entity_records,
        )
        system_prompt = PROMPTS["entity_extraction_system_prompt"].format(
            **context_base
        )

    tokenizer = global_config.get("tokenizer")

    def _heading_block(chunk_data: dict[str, Any]) -> str:
        heading_path = _truncate_section_context(
            format_heading_context(chunk_data),
            tokenizer,
            DEFAULT_MAX_SECTION_CONTEXT_TOKENS,
        )
        if not heading_path:
            return ""
        return PROMPTS["entity_extraction_section_context"].format(
            heading_path=heading_path
        )

    def render_user_prompt(chunk_data: dict[str, Any]) -> str:
        content = strip_internal_multimodal_markup_for_extraction(
            chunk_data.get("content", "")
        )
        heading_block = _heading_block(chunk_data)
        if use_json_extraction:
            return PROMPTS["entity_extraction_json_user_prompt"].format(
                **{
                    **context_base,
                    "input_text": content,
                    "heading_context_block": heading_block,
                }
            )
        return PROMPTS["entity_extraction_user_prompt"].format(
            **{
                **context_base,
                "input_text": content,
                "heading_context_block": heading_block,
            }
        )

    return system_prompt, render_user_prompt


def _count_tokens(tokenizer: Any, text: str) -> int:
    return len(tokenizer.encode(text))


async def _find_stored_duplicate(
    rag: Any,
    doc_id: str,
    file_path: str,
    content_hash: str,
) -> dict[str, Any] | None:
    doc_status = getattr(rag, "doc_status", None)
    if doc_status is None:
        return None
    existing = await doc_status.get_by_id(doc_id)
    if existing is not None:
        stored_path = str(doc_status_field(existing, "file_path") or "")
        if has_known_document_source(file_path) and unicodedata.normalize(
            "NFC", file_path
        ) == unicodedata.normalize("NFC", stored_path):
            kind = "file_path"
        elif content_hash and content_hash == doc_status_field(
            existing, "content_hash"
        ):
            kind = "content_hash"
        else:
            kind = "doc_id"
        return {
            "doc_id": doc_id,
            "status": _status_value(existing),
            "match_kind": kind,
        }

    if has_known_document_source(file_path):
        resolution = await resolve_source_key_spellings(doc_status, file_path)
        if isinstance(resolution, SourceConflict):
            sample = resolution.sample_doc_ids[0] if resolution.sample_doc_ids else None
            return {
                "doc_id": sample,
                "status": "conflict",
                "match_kind": "file_path",
            }
        if isinstance(resolution, SourceUnique):
            return {
                "doc_id": resolution.doc_id,
                "status": _status_value(resolution.doc),
                "match_kind": "file_path",
            }

    if content_hash:
        match = await get_existing_doc_by_content_hash(
            doc_status, content_hash, candidate_doc_id=doc_id
        )
        if match is not None:
            owner, existing_doc = match
            return {
                "doc_id": owner,
                "status": _status_value(existing_doc),
                "match_kind": "content_hash",
            }
    return None


async def estimate_documents(
    rag: Any,
    input: str | list[str],
    file_paths: str | list[str] | None = None,
    *,
    process_options: str | list[str] = "F",
    chunk_options: dict | list[dict] | None = None,
) -> dict[str, Any]:
    """Run the dry-run estimate for raw text inputs.

    No storage writes or model calls are performed.  See
    :meth:`lightrag.LightRAG.aestimate_insert`.
    """
    documents_in = _normalize_inputs(input)
    paths = _normalize_file_paths(file_paths, len(documents_in))
    process_options_list = [
        _resolve_doc_process_options(value)
        for value in _broadcast_list(
            process_options, len(documents_in), "process_options"
        )
    ]
    chunk_options_list = _broadcast_list(
        chunk_options, len(documents_in), "chunk_options"
    )

    global_config = _prompt_config(rag)
    system_prompt, render_user_prompt = _build_prompt_renderer(global_config)
    system_tokens = _count_tokens(rag.tokenizer, system_prompt)
    max_gleaning = int(getattr(rag, "entity_extract_max_gleaning", 0) or 0)

    docs: list[dict[str, Any]] = []
    source_to_doc_id: dict[str, str] = {}
    content_hash_to_doc_id: dict[str, str] = {}
    seen_doc_ids: set[str] = set()

    for index, raw_content in enumerate(documents_in):
        if not isinstance(raw_content, str):
            raise TypeError(
                f"Document at index {index} must be a string, got {type(raw_content)}"
            )
        content = strip_control_characters(raw_content).strip()
        file_path = paths[index]
        doc_process_options = process_options_list[index]
        chunk_opts = _resolve_chunk_options_for_estimate(
            rag, doc_process_options, chunk_options_list[index]
        )

        known_source = has_known_document_source(file_path)
        if known_source:
            doc_id = compute_mdhash_id(file_path, prefix="doc-")
        else:
            doc_id = compute_mdhash_id(content, prefix="doc-")
        content_hash = compute_text_content_hash(content)

        source_key = unicodedata.normalize("NFC", file_path)
        duplicate_of: dict[str, Any] | None = None
        if known_source and source_key in source_to_doc_id:
            duplicate_of = {
                "doc_id": source_to_doc_id[source_key],
                "status": "batch_duplicate",
                "match_kind": "file_path",
            }
        elif content_hash in content_hash_to_doc_id:
            duplicate_of = {
                "doc_id": content_hash_to_doc_id[content_hash],
                "status": "batch_duplicate",
                "match_kind": "content_hash",
            }
        elif doc_id in seen_doc_ids:
            duplicate_of = {
                "doc_id": doc_id,
                "status": "batch_duplicate",
                "match_kind": "doc_id",
            }
        else:
            duplicate_of = await _find_stored_duplicate(
                rag, doc_id, file_path, content_hash
            )

        if duplicate_of is None:
            seen_doc_ids.add(doc_id)
            if known_source:
                source_to_doc_id[source_key] = doc_id
            if content_hash:
                content_hash_to_doc_id[content_hash] = doc_id

        chunking_result = await run_in_chunking_executor(
            _chunk_document, rag, content, doc_process_options, chunk_opts
        )
        chunks = build_chunks_dict_from_chunking_result(
            chunking_result, doc_id=doc_id, file_path=file_path
        )

        content_tokens = _count_tokens(rag.tokenizer, content)
        chunk_token_counts = [
            int(
                chunk.get("tokens")
                or _count_tokens(rag.tokenizer, chunk.get("content", ""))
            )
            for chunk in chunks.values()
        ]
        chunk_count = len(chunk_token_counts)
        skip_kg = parse_process_options(doc_process_options).skip_kg
        if skip_kg or chunk_count == 0:
            extraction_calls = 0
            max_gleaning_calls = 0
            extraction_input_tokens = 0
            cacheable_prompt_tokens = 0
        else:
            extraction_calls = chunk_count
            max_gleaning_calls = chunk_count if max_gleaning > 0 else 0
            user_prompt_tokens = 0
            for chunk in chunks.values():
                user_prompt = render_user_prompt(chunk)
                user_prompt_tokens += _count_tokens(rag.tokenizer, user_prompt)
            cacheable_prompt_tokens = system_tokens * extraction_calls
            extraction_input_tokens = cacheable_prompt_tokens + user_prompt_tokens
        embedding_tokens = sum(chunk_token_counts)

        docs.append(
            {
                "doc_id": doc_id,
                "file_path": file_path,
                "duplicate_of": duplicate_of,
                "content_tokens": content_tokens,
                "chunk_count": chunk_count,
                "min_chunk_tokens": min(chunk_token_counts)
                if chunk_token_counts
                else 0,
                "max_chunk_tokens": max(chunk_token_counts)
                if chunk_token_counts
                else 0,
                "extraction_calls": extraction_calls,
                "max_gleaning_calls": max_gleaning_calls,
                "extraction_input_tokens": extraction_input_tokens,
                "cacheable_prompt_tokens": cacheable_prompt_tokens,
                "embedding_tokens": embedding_tokens,
            }
        )

    indexed_docs = [doc for doc in docs if doc["duplicate_of"] is None]
    total: dict[str, Any] = {
        "documents": len(indexed_docs),
        "indexed_documents": len(indexed_docs),
        "duplicate_documents": len(docs) - len(indexed_docs),
        "content_tokens": sum(doc["content_tokens"] for doc in indexed_docs),
        "chunk_count": sum(doc["chunk_count"] for doc in indexed_docs),
        "extraction_calls": sum(doc["extraction_calls"] for doc in indexed_docs),
        "max_gleaning_calls": sum(doc["max_gleaning_calls"] for doc in indexed_docs),
        "extraction_input_tokens": sum(
            doc["extraction_input_tokens"] for doc in indexed_docs
        ),
        "cacheable_prompt_tokens": sum(
            doc["cacheable_prompt_tokens"] for doc in indexed_docs
        ),
        "embedding_tokens": sum(doc["embedding_tokens"] for doc in indexed_docs),
    }

    return {
        "documents": docs,
        "total": total,
        "notes": list(ESTIMATE_NOTES),
    }
