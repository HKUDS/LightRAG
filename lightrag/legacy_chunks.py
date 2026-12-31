"""Ownership checks for pipeline chunks written before upgrade."""

import re
from collections import defaultdict
from collections.abc import Collection

from lightrag.base import DocStatus
from lightrag.config_store import (
    CHUNK_OWNERSHIP_SUFFIX,
    config_key,
    flush_configuration_storage,
    make_config_row,
    read_config_row_strict,
)
from lightrag.utils import logger
from lightrag.utils_pipeline import doc_status_custom_chunk_patch, doc_status_field

LEGACY_ID = re.compile(r"chunk-[0-9a-f]{32}")
REPAIR_TOOL = "python -m lightrag.tools.repair_shared_chunks"
VERIFIED = {"phase": "verified"}


class SharedChunkConflict(RuntimeError):
    """The workspace needs offline repair before this purge can proceed."""


async def read_ownership(rag):
    key = config_key(rag.workspace, CHUNK_OWNERSHIP_SUFFIX)
    row = await read_config_row_strict(rag.configuration_storage, key)
    if row is None:
        return None
    value = row.get("value")
    if (
        type(row.get("schema_version")) is not int
        or row["schema_version"] != 1
        or row.get("workspace") != rag.workspace
        or not isinstance(value, dict)
    ):
        raise ValueError(f"Invalid chunk ownership record {key}")
    if value == VERIFIED:
        return value
    plan = value.get("owners")
    if isinstance(plan, dict):
        raise ValueError(
            f"Obsolete repair checkpoint in {key}. Restore the consistent pre-repair backup and rerun."
        )
    if (
        value.get("phase") not in ("copy", "retire")
        or not isinstance(plan, list)
        or not plan
    ):
        raise ValueError(f"Invalid chunk ownership state in {key}")
    chunks = set()
    for entry in plan:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid ownership entry in {key}")
        chunk, docs = entry.get("chunk_id"), entry.get("doc_ids")
        if (
            not isinstance(chunk, str)
            or not LEGACY_ID.fullmatch(chunk)
            or chunk in chunks
            or not isinstance(docs, list)
            or not all(isinstance(doc, str) for doc in docs)
            or len(set(docs)) != len(docs)
            or len(docs) < 2
        ):
            raise ValueError(f"Invalid ownership entry in {key}")
        chunks.add(chunk)
    if value["phase"] == "retire":
        obsolete = value.get("delete")
        if not isinstance(obsolete, list) or not all(
            isinstance(item, str) and item in chunks for item in obsolete
        ):
            raise ValueError(f"Invalid chunk retirement set in {key}")
    return value


async def record_ownership(rag, value, writer):
    config = rag.configuration_storage
    key = config_key(rag.workspace, CHUNK_OWNERSHIP_SUFFIX)
    row = make_config_row(
        scope_workspace=rag.workspace,
        suffix=CHUNK_OWNERSHIP_SUFFIX,
        value=value,
        updated_by=writer,
    )
    await config.upsert({key: row})
    await flush_configuration_storage(config, key)
    if await read_ownership(rag) != value:
        raise RuntimeError(f"Chunk ownership checkpoint {key} did not persist")


async def scan_manifests(rag):
    docs = await rag.doc_status.get_docs_by_statuses(list(DocStatus), strict=True)
    owners = defaultdict(set)
    for doc_id, doc in docs.items():
        staged = doc_status_custom_chunk_patch(doc) or {}
        for ids in (
            doc_status_field(doc, "chunks_list", None),
            staged.get("chunk_ids", []),
        ):
            if ids is None:
                continue
            if not isinstance(ids, list):
                raise ValueError(f"Invalid chunk manifest on {doc_id}")
            for chunk in ids:
                if LEGACY_ID.fullmatch(chunk):
                    owners[chunk].add(doc_id)
    return docs, owners


async def guard_legacy_chunk_prefixes(
    rag, doc_id: str, chunk_ids: Collection[str]
) -> None:
    """Refuse to overwrite or purge another document's old callback chunks."""
    # Old callbacks wrote doc_id + "-" + chunk_id. Only prefixes ending at
    # a hyphen can be other owners, even for a key that looks positional.
    # The physical row knows only the last writer. Check both directions
    # against manifests, independently of the content-hash verification.
    prefix = f"{doc_id}-"
    keys = {key for key in chunk_ids if key.startswith(prefix)}
    candidates = {
        key[: match.start()]
        for key in keys
        for match in re.finditer("-", key)
        if match.start() > 0 and match.start() != len(doc_id)
    }
    if not candidates:
        return
    docs = await rag.doc_status.get_full_docs_by_ids(sorted(candidates), strict=True)
    for owner, status in docs.items():
        manifest = doc_status_field(status, "chunks_list", None)
        if manifest is None:
            continue
        if not isinstance(manifest, list):
            raise ValueError(f"Invalid chunk manifest on {owner}")
        shared = keys.intersection(manifest)
        if shared:
            raise SharedChunkConflict(
                f"Chunk {min(shared)} for {doc_id} is claimed by {owner}. "
                "Restore a consistent backup or re-index the original documents "
                "in a clean workspace."
            )


async def guard_legacy_purge(rag, doc_id, chunk_ids):
    await guard_legacy_chunk_prefixes(rag, doc_id, chunk_ids)
    legacy = {key for key in chunk_ids if LEGACY_ID.fullmatch(key)}
    if not legacy:
        return
    state = await read_ownership(rag)
    if state == VERIFIED:
        return
    if state:
        raise SharedChunkConflict(
            f"Resume the offline repair with {REPAIR_TOOL} --apply"
        )
    docs, owners = await scan_manifests(rag)
    if doc_id not in docs:
        raise RuntimeError(f"Ownership scan missed the document being purged: {doc_id}")
    for chunk in sorted(legacy):
        others = owners[chunk] - {doc_id}
        if others:
            raise SharedChunkConflict(
                f"{doc_id} shares {chunk} with {sorted(others)}. Stop workspace writers "
                f"and run {REPAIR_TOOL} (preview), then --apply before retrying."
            )
    if not any(len(claims) > 1 for claims in owners.values()):
        await record_ownership(rag, VERIFIED, "lightrag.purge")
    else:
        logger.warning(
            "[%s] Other documents share legacy chunk IDs. Stop workspace writers and run %s.",
            rag.workspace,
            REPAIR_TOOL,
        )
