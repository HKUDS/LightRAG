#!/usr/bin/env python3
"""
Add ``full_doc_id`` as a filter field to an existing MongoDB chunk vector index.

``QueryParam.doc_ids`` filters the chunk vector search by document, and Atlas
Vector Search accepts that filter only on a field the index declares as a
``filter`` field. New chunk indexes declare it; an index created before that
does not, and the server leaves it alone and refuses ``doc_ids`` (unfiltered
queries keep working) until this tool has run.

What it does, for ONE workspace's chunk index:

1. reads the index; stops with nothing to do when it is missing, or when
   Atlas already serves the field (proven by a filtered search). A field
   submitted earlier but still building is waited for, not resubmitted;
2. asks Atlas to update the index in place. Atlas documents that the old
   index keeps serving queries while the new version builds. A build with
   the field that FAILED in an earlier run is retried the same way, unless
   ``--recreate`` is given;
3. only with ``--recreate``, and only when Atlas refuses the update or the
   build with the field already FAILED: drops the index and creates it
   again. Every vector query on the collection, unfiltered ones included,
   fails until the new index is built; the tool says so and asks for
   confirmation first (``--yes`` skips the question). An update that got no
   answer, or hit a time limit, is never followed by a drop;
4. waits until Atlas serves the field (READY) and a filtered
   ``$vectorSearch`` succeeds; a build that FAILED stops the wait at once.

If creating fails after the drop, the index stays dropped and the tool says
so; the server creates it, with the filter field, at its next start.

It never changes documents or vectors, and never another workspace. A running
server needs no restart: it re-reads the index before refusing doc_ids.

Usage:
    lightrag-migrate-mongo-doc-filter [--workspace NAME] [--recreate [--yes]]
    python -m lightrag.tools.migrate_mongo_doc_filter

Reads the same ``.env`` / environment as the server (``MONGO_URI``,
``MONGO_DATABASE``, ``WORKSPACE``, ``MONGODB_WORKSPACE``).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from typing import Any, Callable

from dotenv import load_dotenv

from lightrag.namespace import NameSpace
from lightrag.utils import normalize_server_workspace, setup_logger, validate_workspace

OUTAGE_WARNING = (
    "Recreating drops the index first: every vector query on this collection, "
    "unfiltered ones included, fails until the new index is built (6 to 30 "
    "seconds per 100,000 chunks of 384 dimensions on a laptop with MongoDB "
    "Atlas Local; longer on larger collections)."
)
CONFIRM_WORD = "recreate"


async def _find_index(collection: Any, name: str) -> dict | None:
    cursor = await collection.list_search_indexes(name)
    for index in await cursor.to_list(length=None):
        if index.get("name") == name:
            return index
    return None


def _with_doc_filter(definition: dict) -> dict:
    fields = [dict(f) for f in (definition or {}).get("fields", [])]
    fields.append({"type": "filter", "path": "full_doc_id"})
    return {**definition, "fields": fields}


def _vector_dimension(definition: dict) -> int | None:
    for spec in definition.get("fields", []):
        if spec.get("type") == "vector" and spec.get("path") == "vector":
            dim = spec.get("numDimensions")
            return dim if isinstance(dim, int) else None
    return None


def _errmsg(e: Exception) -> str:
    """The server's message; the full error also carries cluster metadata."""
    return (getattr(e, "details", None) or {}).get("errmsg") or str(e)


def _failure_detail(index: dict) -> str:
    """Atlas's own account of a failed build, when it gives one."""
    message = index.get("message")
    if not message:
        for detail in index.get("statusDetail") or []:
            if isinstance(detail, dict):
                staged = detail.get("stagedIndex") or detail.get("mainIndex") or {}
                message = staged.get("message") or detail.get("message")
                if message:
                    break
    return f": {message}" if message else ""


_ANY = object()


def _version(index: dict | None) -> int | None:
    """``latestDefinitionVersion.version``: bumped by every accepted update."""
    version = (index or {}).get("latestDefinitionVersion")
    return version.get("version") if isinstance(version, dict) else None


def _queryable_with_field(index: dict) -> bool:
    """READY and serving the field. Stricter than the server's rule, which
    also counts a first build: the tool's success is a filtered search, and an
    index still building answers none."""
    from lightrag.kg.mongo_impl import serves_doc_filter

    return index.get("status") == "READY" and serves_doc_filter(index)


async def _probe(collection: Any, name: str, dim: int) -> str | None:
    """Run a filtered ``$vectorSearch``; the error text, or None when it ran."""
    from pymongo.errors import PyMongoError

    probe = [
        {
            "$vectorSearch": {
                "index": name,
                "path": "vector",
                "queryVector": [1.0] + [0.0] * (dim - 1),
                "numCandidates": 1,
                "limit": 1,
                "filter": {"full_doc_id": {"$in": ["__lightrag_probe__"]}},
            }
        },
        {"$project": {"_id": 1}},
    ]
    try:
        cursor = await collection.aggregate(probe)
        await cursor.to_list(length=None)
    except PyMongoError as e:
        return _errmsg(e)
    return None


async def _wait_until_filterable(
    collection: Any,
    name: str,
    dim: int,
    *,
    timeout: float,
    interval: float,
    say: Callable[[str], None],
    stale_failed: Any = _ANY,
) -> str | None:
    """Wait until Atlas serves the field, then prove it with a filtered
    ``$vectorSearch``. None on success, otherwise what went wrong: a build
    that FAILED stops the wait at once rather than running out the clock.

    ``stale_failed`` is for an index that was already FAILED before this run
    sent its update: a FAILED status then stops the wait only once the
    definition version moved past it, since Atlas may still list the old
    failure; with no version reported, it never stops the wait early.
    """
    deadline = time.monotonic() + timeout
    last_status = None
    seen = False
    while True:
        index = await _find_index(collection, name)
        status = (index or {}).get("status")
        if status != last_status:
            say(f"index status: {status or 'absent'}")
            last_status = status
        if index is None and seen:
            # Dropped meanwhile (by someone else): nothing left to wait for.
            # Only once seen, in case a listing right after a create lags
            # (not observed on Atlas Local, so no test pins the guard).
            return (
                "the index disappeared while waiting. Restart the server: it "
                "creates the index, with the filter field, at startup."
            )
        seen = seen or index is not None
        if index is not None and _queryable_with_field(index):
            break
        if status == "FAILED" and (
            stale_failed is _ANY
            or (_version(index) is not None and _version(index) != stale_failed)
        ):
            return (
                f"the index build FAILED{_failure_detail(index)}. Fix the cause "
                "and rerun: without --recreate the tool retries in place, with "
                "--recreate it drops and rebuilds the index."
            )
        if time.monotonic() >= deadline:
            return (
                f"Atlas did not serve the filter field within {timeout:g}s "
                f"(status {status or 'absent'}). Rerun the tool to keep waiting; "
                "doc_ids stays refused until it does."
                + (
                    " An index that stays FAILED needs --recreate."
                    if status == "FAILED"
                    else ""
                )
            )
        await asyncio.sleep(interval)
    error = await _probe(collection, name, dim)
    if error is not None:
        return f"the index is READY but a filtered search failed: {error}"
    return None


async def migrate(
    db: Any,
    workspace: str,
    *,
    recreate: bool,
    confirm: Callable[[], bool],
    timeout: float = 3600.0,
    interval: float = 5.0,
    say: Callable[[str], None] = print,
) -> int:
    """Run the migration for ``workspace``; return the process exit code.

    Exit 0 only once a filtered ``$vectorSearch`` has succeeded (or there is
    nothing to migrate); every other outcome is 1 with the reason said.
    """
    from pymongo.errors import (
        ExecutionTimeout,
        OperationFailure,
        PyMongoError,
        WTimeoutError,
    )
    from pymongo.operations import SearchIndexModel

    from lightrag.kg.mongo_impl import declares_doc_filter, resolve_vector_index_names

    _, collection_name, index_name = resolve_vector_index_names(
        workspace, NameSpace.VECTOR_STORE_CHUNKS
    )
    say(
        f"workspace '{workspace}': collection '{collection_name}', "
        f"vector index '{index_name}'"
    )
    if collection_name not in await db.list_collection_names():
        say(
            "The collection does not exist; the server creates it, with the "
            "filter field, at its next start."
        )
        return 0
    collection = db.get_collection(collection_name)
    index = await _find_index(collection, index_name)
    if index is None:
        say(
            "The index does not exist; the server creates it, with the filter "
            "field, at its next start."
        )
        return 0
    definition = index.get("latestDefinition") or {}
    dim = _vector_dimension(definition)
    if dim is None:
        say("ERROR: the index definition has no vector field on 'vector'; not changed.")
        return 1
    if _queryable_with_field(index):
        error = await _probe(collection, index_name, dim)
        if error is not None:
            say(
                f"ERROR: the index declares full_doc_id but a filtered search failed: {error}"
            )
            return 1
        say("The index already serves full_doc_id as a filter field; nothing to do.")
        return 0

    declared = declares_doc_filter(definition)
    failed = index.get("status") == "FAILED"
    # Why the in-place route is closed, if it is; None while it is open.
    blocked: str | None = None
    stale_failed: Any = _ANY
    if declared and not failed:
        # Submitted earlier and still building: wait, do not resubmit.
        target = definition
        say("The filter field is already submitted and building; waiting for it.")
    elif declared and recreate:
        # The build with the field already FAILED and the operator asked to
        # recreate: retrying in place again would only repeat the advice.
        target = definition
        blocked = (
            f"The index build with the filter field FAILED{_failure_detail(index)}."
        )
    else:
        # Not declared yet, or declared by a build that FAILED: (re)submit
        # in place before anything destructive is considered.
        target = definition if declared else _with_doc_filter(definition)
        before = _version(index)
        if failed:
            stale_failed = before
            if declared:
                say(
                    f"The index build with the filter field FAILED{_failure_detail(index)}; retrying it in place."
                )
        try:
            await collection.update_search_index(index_name, target)
            say(
                "Update requested; Atlas serves the old index while the new one builds."
            )
        except PyMongoError as e:
            # Whatever the error, look again first: an update that landed is
            # waited for, never answered with a drop.
            current = await _find_index(collection, index_name)
            landed = (
                current is not None
                and declares_doc_filter(current.get("latestDefinition"))
                and (
                    _version(current) != before if before is not None else not declared
                )
            )
            if landed:
                say("The update landed despite the error; waiting for the build.")
            elif isinstance(e, OperationFailure) and not isinstance(
                e, (ExecutionTimeout, WTimeoutError)
            ):
                # Refused by the server. A time limit is an OperationFailure
                # too, but says nothing about whether the update applied.
                blocked = f"The in-place update failed: {_errmsg(e)}"
            else:
                say(
                    f"ERROR: the update request got no answer ({_errmsg(e)}) and the "
                    "index does not show it. Nothing was dropped; rerun the tool."
                )
                return 1

    if blocked is not None:
        say(blocked)
        if not recreate:
            say(
                "Nothing was changed. To drop and recreate the index instead, run "
                "again with --recreate. " + OUTAGE_WARNING
            )
            return 1
        say(OUTAGE_WARNING)
        if not confirm():
            say("Not confirmed; nothing was changed.")
            return 1
        await collection.drop_search_index(index_name)
        say("Index dropped; waiting for it to disappear.")
        deadline = time.monotonic() + timeout
        while await _find_index(collection, index_name) is not None:
            if time.monotonic() >= deadline:
                say(
                    "ERROR: the dropped index is still listed. Once it is gone, "
                    "restart the server: it creates the index, with the filter "
                    "field, at startup."
                )
                return 1
            await asyncio.sleep(interval)
        try:
            await collection.create_search_index(
                SearchIndexModel(
                    definition=target, name=index_name, type="vectorSearch"
                )
            )
            say("Index created; vector queries fail until it is built.")
        except PyMongoError as e:
            # A server that (re)started meanwhile creates the index itself,
            # with the filter field; anything else leaves it dropped.
            current = await _find_index(collection, index_name)
            if current is None or not declares_doc_filter(
                current.get("latestDefinition")
            ):
                say(
                    f"ERROR: creating the index failed after it was dropped: "
                    f"{_errmsg(e)}. Vector queries on this collection fail until it "
                    "exists: restart the server, which creates it with the filter "
                    "field at startup."
                )
                return 1
            say("The index was created meanwhile, with the filter field.")

    error = await _wait_until_filterable(
        collection,
        index_name,
        dim,
        timeout=timeout,
        interval=interval,
        say=say,
        stale_failed=_ANY if blocked is not None else stale_failed,
    )
    if error is not None:
        say(f"ERROR: {error}")
        return 1
    say(
        "Done: Atlas serves full_doc_id as a filter field and a filtered search succeeds."
    )
    say("A running LightRAG server accepts doc_ids from its next query on.")
    return 0


def _workspace_argument(value: str) -> str:
    try:
        return validate_workspace(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def _ask() -> bool:
    if not sys.stdin.isatty():
        print("Refusing to recreate without a terminal to confirm on; pass --yes.")
        return False
    return (
        input(f"Type '{CONFIRM_WORD}' to drop and recreate the index: ") == CONFIRM_WORD
    )


async def _run(args: argparse.Namespace) -> int:
    from lightrag.kg.mongo_impl import ClientManager

    workspace = (
        args.workspace
        if args.workspace is not None
        else normalize_server_workspace(os.getenv("WORKSPACE", "")) or ""
    )
    from pymongo.errors import PyMongoError

    try:
        db = await ClientManager.get_client()
    except PyMongoError as e:
        print(f"ERROR: cannot connect to MongoDB: {_errmsg(e)}")
        return 1
    try:
        return await migrate(
            db,
            workspace,
            recreate=args.recreate,
            confirm=(lambda: True) if args.yes else _ask,
            timeout=args.timeout,
        )
    except PyMongoError as e:
        # Any other MongoDB error: the server's message, not a traceback.
        print(f"ERROR: {_errmsg(e)}. Rerun the tool once the cause is fixed.")
        return 1
    finally:
        await ClientManager.release_client(db)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Add full_doc_id as a filter field to a MongoDB chunk vector index."
    )
    parser.add_argument(
        "--workspace",
        default=None,
        type=_workspace_argument,
        help="Exact workspace name; an empty string for the default workspace. "
        "If omitted, WORKSPACE is normalized as by the server. MONGODB_WORKSPACE "
        "still overrides it, as in the server.",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="If Atlas refuses the in-place update, or a build with the field "
        "already failed, drop and recreate the index. " + OUTAGE_WARNING,
    )
    parser.add_argument(
        "--yes", action="store_true", help="Do not ask before recreating."
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=3600.0,
        help="Seconds to wait for the index build (default 3600).",
    )
    args = parser.parse_args(argv)
    # Environment and logging only when run as a tool, never on import.
    load_dotenv(dotenv_path=".env", override=False)
    setup_logger("lightrag", level="INFO")
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
