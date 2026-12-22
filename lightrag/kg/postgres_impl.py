import asyncio
import time
import hashlib
import json
import os
import random
import re
import datetime
from datetime import timezone
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    ClassVar,
    Collection,
    Sequence,
    TypeVar,
    Union,
    final,
)
import numpy as np
import configparser
import ssl
import types
import itertools

from lightrag.types import KnowledgeGraph, KnowledgeGraphNode, KnowledgeGraphEdge

from tenacity import (
    AsyncRetrying,
    RetryCallState,
    retry,
    retry_if_exception,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
    wait_fixed,
)

from ..base import (
    CURSOR_END,
    CURSOR_START,
    BaseGraphStorage,
    BaseKVStorage,
    BaseVectorStorage,
    CursorAfter,
    CursorPosition,
    DocProcessingStatus,
    DocSchedulingRecord,
    DocStatus,
    DocStatusPage,
    DocStatusStorage,
    SourceAbsent,
    SourceConflict,
    SourceConflictPage,
    SourceConflictRepairResult,
    SourceConflictSummary,
    SourceResolution,
    SourceUnique,
)
from ..constants import CUSTOM_CHUNK_PATCH_METADATA_KEY, DEFAULT_QUERY_PRIORITY
from ..exceptions import (
    DataMigrationError,
    PostgresSchemaProvisioningError,
    SourceConflictRepairCASError,
    StorageCapabilityError,
    StorageControlPlaneError,
    StorageRecordNotFoundError,
    VectorSpaceMismatchError,
)
from ..namespace import CONFIG_CONTAINER_TAG, NameSpace, is_namespace
from ..utils import (
    logger,
    ENV_BOOL_TRUE_WORDS,
    ENV_BOOL_FALSE_WORDS,
    compute_mdhash_id,
    _cooperative_yield,
    get_env_value,
    performance_timing_log,
    validate_workspace,
    validate_workspace_override,
)
from ..kg.shared_storage import get_data_init_lock, get_namespace_lock

import pipmaster as pm

if not pm.is_installed("asyncpg"):
    pm.install("asyncpg")

import asyncpg  # type: ignore
from asyncpg import Pool  # type: ignore

from dotenv import load_dotenv

# use the .env that is inside the current folder
# allows to use different .env file for each lightrag instance
# the OS environment variables take precedence over the .env file
load_dotenv(dotenv_path=".env", override=False)

T = TypeVar("T")

# PostgreSQL identifier length limit (in bytes)
PG_MAX_IDENTIFIER_LENGTH = 63
# A model-suffixed vector table as the catalog reports it: ``..._{model}_{dim}d``.
_MODEL_TABLE_RE = re.compile(r"[a-z0-9_]+_\d+d")

# Flush-time batching limits shared by the PostgreSQL non-graph write paths
# (PGKVStorage, PGVectorStorage, PGDocStatusStorage). Mirrors the MONGO_* /
# OPENSEARCH_* contract: the payload-byte budget is the primary limiter and the
# record-count caps are a secondary guard. Unlike Mongo/OpenSearch there is no
# single server-side bulk message to stay under -- asyncpg's executemany
# pipelines each row over a reused prepared statement -- so for PostgreSQL the
# byte budget mainly bounds client-side peak memory and transaction duration.
# The default record cap keeps PGKVStorage's historical 200 behaviour; delete
# ids are short strings so a larger count cap is safe.
DEFAULT_PG_UPSERT_MAX_PAYLOAD_BYTES = 16 * 1024 * 1024  # 16 MiB
DEFAULT_PG_UPSERT_MAX_RECORDS_PER_BATCH = 200
DEFAULT_PG_DELETE_MAX_RECORDS_PER_BATCH = 1000

# Connection-level failures that are worth retrying rather than reporting. Module-level
# so that code without a PostgreSQLDB instance in hand -- notably the static
# configure_age_extension -- can tell "the connection blipped" from "the server answered
# something we cannot use", and let the former reach _run_with_retry unwrapped.
TRANSIENT_DB_EXCEPTIONS: tuple[type[BaseException], ...] = (
    asyncio.TimeoutError,
    TimeoutError,
    ConnectionError,
    OSError,
    asyncpg.exceptions.InterfaceError,
    asyncpg.exceptions.TooManyConnectionsError,
    asyncpg.exceptions.CannotConnectNowError,
    asyncpg.exceptions.PostgresConnectionError,
    asyncpg.exceptions.ConnectionDoesNotExistError,
    asyncpg.exceptions.ConnectionFailureError,
)

# First Apache AGE version whose graph queries can crash the PostgreSQL backend from
# PGGraphStorage. Deliberately an upper bound rather than a blocklist of known-bad
# points: a later AGE release is only safe once someone has verified it, and letting
# unverified versions through would defeat the check. Raise this only with evidence.
# See https://github.com/apache/age/issues/2500.
AGE_FIRST_UNSUPPORTED_VERSION = (1, 8, 0)
AGE_ALLOW_UNSUPPORTED_ENV = "POSTGRES_AGE_ALLOW_UNSUPPORTED_VERSION"

# Both sources are consulted, because neither alone sees every affected deployment.
# pg_extension.extversion is the version of the SQL script that was last run against
# this database, so it does not move when the binaries are swapped underneath it:
# starting 1.8.0 binaries over a data directory created under 1.7.0 leaves it at
# '1.7.0' while the 1.8.0 age.so is what actually executes. default_version comes from
# the on-disk age.control and therefore tracks the binaries.
#
# Two independent lookups rather than one join, because the two catalogs do not fail
# alike. pg_extension is an ordinary catalog table. pg_available_extensions is a view
# that parses every control file in the sharedir, so one malformed file belonging to an
# unrelated extension makes the whole view raise -- and that says nothing about AGE, so
# it must not be able to refuse startup on a server that has no AGE at all. Read apart,
# each source can be missing or unreadable on its own, and "neither catalog names age"
# -- the only state where there is genuinely nothing to gate -- means both lookups
# returned None *and* both actually answered: a lookup that failed is not a lookup that
# found nothing. default_version is itself NULLABLE, so the available lookup is read with
# fetchrow rather than fetchval -- a row naming 'age' with a NULL version is an age.control
# that is on disk, which is the opposite of the absence a bare None would suggest.
# The asymmetry in how these two are read is load-bearing, not an oversight to tidy up:
# the installed lookup may use fetchval only because pg_extension.extversion is
# text NOT NULL, so "no row" and "NULL value" cannot both occur there. Giving the
# available lookup the same treatment would reopen the bug the paragraph above describes.
AGE_INSTALLED_SQL = "SELECT extversion FROM pg_extension WHERE extname = 'age'"
AGE_AVAILABLE_SQL = (
    "SELECT default_version FROM pg_available_extensions WHERE name = 'age'"
)


# Distinguishes "this source said nothing" from "this source said something we cannot
# read". Both used to collapse to None, which let an unreadable source be ignored while
# its sibling decided alone -- exactly the in-place-upgrade hole the second source exists
# to close. A named type rather than a bare object() so that the return annotation below
# stays narrower than `object`, and a type checker can still catch a caller that treats
# the sentinel as a version.
class _AgeVersionUnparseable:
    """Singleton marker: the source is present but not a version we understand."""


_AGE_VERSION_UNPARSEABLE = _AgeVersionUnparseable()

# Exactly three ASCII numeric components. Signs, PEP-515 underscores and non-ASCII
# digits are all accepted by int() but are not things AGE reports, and short forms are
# deliberately no longer padded to three: a value we had to repair before comparing it
# is not a value we read, and per AGE_FIRST_UNSUPPORTED_VERSION anything we have not
# verified must not reach the safe side of the comparison.
_AGE_VERSION_RE = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")


def _parse_age_version(
    raw: Any,
) -> tuple[int, int, int] | _AgeVersionUnparseable | None:
    """Parse an Apache AGE version string into a comparable tuple.

    Returns None only if the source is absent (``raw is None``), so that a source this
    deployment simply does not have cannot stop the other from deciding. Returns
    ``_AGE_VERSION_UNPARSEABLE`` if the source is present but is not a version we
    understand -- including present-but-blank: that is an *unverified* version, not a
    silent one, and by the policy stated on AGE_FIRST_UNSUPPORTED_VERSION an unverified
    version must not be let through. An unrecognised value is reported through that
    return value rather than as an exception; the caller decides.
    """
    if raw is None:
        return None
    raw_str = str(raw)
    if not _AGE_VERSION_RE.fullmatch(raw_str):
        return _AGE_VERSION_UNPARSEABLE
    major, minor, patch = (int(p) for p in raw_str.split("."))
    return (major, minor, patch)


def _estimate_record_bytes(record: tuple[Any, ...]) -> int:
    """Estimate the serialized byte size of one asyncpg parameter tuple.

    A splitting *heuristic* for ``_chunk_by_budget``, not the exact wire size.
    numpy vectors dominate vector rows and large text dominates KV rows, so the
    estimate sums those accurately and treats scalars as a small constant:

      * ``np.ndarray`` -> ``.nbytes`` (the binary pgvector payload)
      * ``str`` -> UTF-8 byte length
      * ``bytes`` / ``bytearray`` -> ``len``
      * ``dict`` / ``list`` -> compact-JSON UTF-8 length (already-serialized
        JSON columns are passed as ``str`` and handled above; this covers any
        not-yet-serialized field)
      * ``None`` -> 0
      * everything else (int / float / datetime / ...) -> a small constant
    """
    total = 0
    for field_value in record:
        if isinstance(field_value, np.ndarray):
            total += field_value.nbytes
        elif isinstance(field_value, str):
            total += len(field_value.encode("utf-8"))
        elif isinstance(field_value, (bytes, bytearray)):
            total += len(field_value)
        elif field_value is None:
            total += 0
        elif isinstance(field_value, (dict, list)):
            total += len(
                json.dumps(
                    field_value,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    default=str,
                ).encode("utf-8")
            )
        else:
            total += 16
    return total


def _chunk_by_budget(
    items: list[T],
    size_of: Callable[[T], int],
    max_payload_bytes: int,
    max_records_per_batch: int,
) -> list[tuple[list[T], int]]:
    """Split items into batches by estimated payload size (primary) and count.

    The byte budget is the primary limiter: items accumulate until adding the
    next one would exceed ``max_payload_bytes``, then a new batch starts.
    ``size_of(item)`` returns an item's estimated serialized byte size. A single
    item larger than the byte budget is emitted as its own batch rather than
    raising; the server stays the final arbiter. A non-positive limit disables
    that dimension. Returns ``(batch, summed_estimated_bytes)`` tuples (the
    estimate is used for logging). Semantically identical to mongo_impl's
    ``_chunk_by_budget``.
    """
    if not items:
        return []

    payload_limit = max_payload_bytes if max_payload_bytes > 0 else float("inf")
    records_limit = max_records_per_batch if max_records_per_batch > 0 else float("inf")

    batches: list[tuple[list[T], int]] = []
    current: list[T] = []
    # JSON array overhead ("[]")
    current_bytes = 2

    for item in items:
        item_bytes = size_of(item)
        # If current batch not empty, a comma is needed before next element.
        separator_overhead = 1 if current else 0
        next_bytes = current_bytes + separator_overhead + item_bytes

        if current and (len(current) >= records_limit or next_bytes > payload_limit):
            batches.append((current, current_bytes))
            current = []
            current_bytes = 2
            next_bytes = current_bytes + item_bytes

        current.append(item)
        current_bytes = next_bytes

    if current:
        batches.append((current, current_bytes))

    return batches


def _resolve_pg_batch_limits() -> tuple[int, int, int]:
    """Resolve flush-time batching limits from env, with module defaults.

    Shared by every PostgreSQL non-graph write path so the byte/record caps that
    bound a single ``executemany`` / ``DELETE ... ANY($2)`` are consistent across
    all of them. A non-positive value disables that splitting dimension and logs
    a warning. Returns ``(upsert_payload_bytes, upsert_records, delete_records)``.
    """
    upsert_payload_bytes = int(
        os.environ.get(
            "POSTGRES_UPSERT_MAX_PAYLOAD_BYTES",
            str(DEFAULT_PG_UPSERT_MAX_PAYLOAD_BYTES),
        )
    )
    upsert_records = int(
        os.environ.get(
            "POSTGRES_UPSERT_MAX_RECORDS_PER_BATCH",
            str(DEFAULT_PG_UPSERT_MAX_RECORDS_PER_BATCH),
        )
    )
    delete_records = int(
        os.environ.get(
            "POSTGRES_DELETE_MAX_RECORDS_PER_BATCH",
            str(DEFAULT_PG_DELETE_MAX_RECORDS_PER_BATCH),
        )
    )
    if upsert_payload_bytes <= 0:
        logger.warning(
            f"POSTGRES_UPSERT_MAX_PAYLOAD_BYTES={upsert_payload_bytes} is non-positive, disable payload-size splitting"
        )
    if upsert_records <= 0:
        logger.warning(
            f"POSTGRES_UPSERT_MAX_RECORDS_PER_BATCH={upsert_records} is non-positive, disable upsert record-count splitting"
        )
    if delete_records <= 0:
        logger.warning(
            f"POSTGRES_DELETE_MAX_RECORDS_PER_BATCH={delete_records} is non-positive, disable delete record-count splitting"
        )
    return upsert_payload_bytes, upsert_records, delete_records


# Transaction-local statement that lets a filtered ANN scan continue past
# rejected candidates, per vector index type (pgvector >= 0.8). Must stay LOCAL;
# see docs/design/PgVectorFilteredSearch.md.
_ITERATIVE_SCAN_SQL: dict[str, str] = {
    "HNSW": "SET LOCAL hnsw.iterative_scan = strict_order",
    "HNSW_HALFVEC": "SET LOCAL hnsw.iterative_scan = strict_order",
    "IVFFLAT": "SET LOCAL ivfflat.iterative_scan = relaxed_order",
}

# HNSW index types whose ANN scan is bounded by ``hnsw.ef_search``.
_HNSW_INDEX_TYPES = frozenset({"HNSW", "HNSW_HALFVEC"})
# pgvector's default for hnsw.ef_search, used when the GUC is not yet defined,
# and the largest value the GUC accepts (setting more raises).
_PGVECTOR_DEFAULT_EF_SEARCH = 40
_PGVECTOR_MAX_EF_SEARCH = 1000

_DISTANCE_COLUMN = "_distance"


# Transaction-scoped advisory lock under which one server at a time ensures
# a chunk table's doc_ids index ($1 = index name). Transaction-scoped so that
# a transaction-pooling proxy keeps the lock, the check and the build on one
# backend; it is released by the COMMIT or ROLLBACK that ends the build.
_DOC_FILTER_INDEX_LOCK_SQL = (
    "SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))"
)


def _with_distance_resort(sql: str, vector_cast: str) -> str:
    """Wrap an IVFFLAT vector query so its rows come back in distance order.

    Required for ``ivfflat.iterative_scan = relaxed_order``, whose rows are not
    ordered. The wrapper adds a ``_DISTANCE_COLUMN`` that the caller must remove
    from every row. Why this form: docs/design/PgVectorFilteredSearch.md.
    """
    with_distance, replaced = re.subn(
        r"\n(\s*)FROM ",
        lambda m: (
            f",\n{m.group(1)}content_vector <=> $4::{vector_cast} "
            f"AS {_DISTANCE_COLUMN}\n{m.group(1)}FROM "
        ),
        sql.strip().rstrip(";"),
        count=1,
    )
    if replaced != 1:
        raise RuntimeError("vector query template has no top-level FROM line")
    return (
        f"WITH relaxed AS MATERIALIZED ({with_distance}) "
        f"SELECT * FROM relaxed ORDER BY {_DISTANCE_COLUMN} + 0"
    )


# All known vector index suffixes, used to drop conflicting indexes when switching types
_VECTOR_INDEX_SUFFIXES = [
    "hnsw_cosine",
    "hnsw_halfvec_cosine",
    "ivfflat_cosine",
    "vchordrq_cosine",
]


# pgvector refuses to build these index types above these dimensions. VCHORDRQ
# is absent: VectorChord's own limit is far above any embedding model.
_VECTOR_INDEX_MAX_DIMS = {
    "HNSW": 2000,
    "IVFFLAT": 2000,
    "HNSW_HALFVEC": 4000,
}


def _check_vector_index_dimension(index_type: str | None, embedding_dim: int) -> None:
    """Refuse an index type that pgvector cannot build for this dimension.

    Must run before any DDL touches the vector table: index creation drops
    the other index types first, so a doomed CREATE INDEX would leave the
    table with no ANN index at all and every query on a sequential scan.

    Raises:
        ValueError: ``embedding_dim`` exceeds the index type's limit.
    """
    if not index_type:
        return
    limit = _VECTOR_INDEX_MAX_DIMS.get(index_type.upper())
    if limit is None or embedding_dim <= limit:
        return
    # Chosen by the dimension, not by the refused type's limit: HNSW at 4096
    # dimensions must not be sent to HNSW_HALFVEC, which refuses it too.
    if embedding_dim <= _VECTOR_INDEX_MAX_DIMS["HNSW_HALFVEC"]:
        hint = (
            "Set POSTGRES_VECTOR_INDEX_TYPE=HNSW_HALFVEC (up to 4000 "
            "dimensions, pgvector >= 0.7.0). On a table that already holds "
            "vectors, the switch converts them in place to 16-bit floats, a "
            "precision loss that switching back cannot undo; back up first if "
            "that matters. Otherwise use VCHORDRQ (VectorChord extension) or "
            "an embedding model with at most 2000 dimensions."
        )
    else:
        hint = (
            "Use POSTGRES_VECTOR_INDEX_TYPE=VCHORDRQ (VectorChord extension), "
            "or an embedding model with at most 4000 dimensions together "
            "with HNSW_HALFVEC."
        )
    raise ValueError(
        f"POSTGRES_VECTOR_INDEX_TYPE={index_type} supports at most {limit} "
        f"dimensions, but the embedding model produces {embedding_dim}. {hint}"
    )


# Legacy vector migration (see docs/design/PostgresLegacyVectorMigration.md).
# One row per (target table, workspace) whose copy has started and has not been
# verified yet. Deliberately NOT in TABLES: it is created on first use, so a
# deployment that never migrates never sees it.
LEGACY_VECTOR_MIGRATION_STATE_TABLE = "LIGHTRAG_VDB_MIGRATION_STATE"
# Rows copied per server-side statement, each its own transaction. Bounds the
# WAL, lock time and rollback cost of one segment; not a tuning knob.
LEGACY_VECTOR_MIGRATION_BATCH_SIZE = 5000


def _safe_index_name(table_name: str, index_suffix: str) -> str:
    """
    Generate a PostgreSQL-safe index name that won't be truncated.

    PostgreSQL silently truncates identifiers to 63 bytes. This function
    ensures index names stay within that limit by hashing long table names.

    Args:
        table_name: The table name (may be long with model suffix)
        index_suffix: The index type suffix (e.g., 'hnsw_cosine', 'id', 'workspace_id')

    Returns:
        A deterministic index name that fits within 63 bytes
    """
    # Construct the full index name
    full_name = f"idx_{table_name.lower()}_{index_suffix}"

    # If it fits within the limit, use it as-is
    if len(full_name.encode("utf-8")) <= PG_MAX_IDENTIFIER_LENGTH:
        return full_name

    # Otherwise, hash the table name to create a shorter unique identifier
    # Keep 'idx_' prefix and suffix readable, hash the middle
    hash_input = table_name.lower().encode("utf-8")
    table_hash = hashlib.md5(hash_input).hexdigest()[:12]  # 12 hex chars

    # Format: idx_{hash}_{suffix} - guaranteed to fit
    # Maximum: idx_ (4) + hash (12) + _ (1) + suffix (variable) = 17 + suffix
    shortened_name = f"idx_{table_hash}_{index_suffix}"

    return shortened_name


async def _pg_vector_sibling_tables(
    db: "PostgreSQLDB", base_table: str, table_name: str
) -> list[str]:
    """Find the exact tables workspace cleanup would delete from.

    Share discovery with No-DDL privilege validation so startup and cleanup
    cannot disagree about the tables whose workspace rows must be removable.
    Visibility follows the whole search path, not just current_schema().
    """
    rows = await db.query(
        """
        SELECT c.relname AS table_name
        FROM pg_catalog.pg_class c
        WHERE c.relkind IN ('r', 'p')
          AND pg_catalog.pg_table_is_visible(c.oid)
          AND c.relname LIKE $1
          AND c.relname <> $2
          AND EXISTS (
              SELECT 1 FROM pg_catalog.pg_attribute a
              WHERE a.attrelid = c.oid
                AND a.attname = 'workspace'
                AND NOT a.attisdropped)
          AND EXISTS (
              SELECT 1 FROM pg_catalog.pg_attribute a
              WHERE a.attrelid = c.oid
                AND a.attname = 'content_vector'
                AND NOT a.attisdropped)
        """,
        [base_table.lower() + "\\_%", table_name.lower()],
        multirows=True,
    )
    prefix = base_table.lower() + "_"
    # LIKE treats underscores as wildcards; only names the suffix fold can
    # produce may be formatted into a DELETE statement.
    return [
        row["table_name"]
        for row in rows or []
        if row["table_name"].startswith(prefix)
        and _MODEL_TABLE_RE.fullmatch(row["table_name"])
    ]


def _timing_details_suffix(**details: Any) -> str:
    parts = [f"{key}={value}" for key, value in details.items()]
    return f" {' '.join(parts)}" if parts else ""


def _dollar_quote(s: str, tag_prefix: str = "AGE") -> str:
    """
    Generate a PostgreSQL dollar-quoted string with a unique tag.

    PostgreSQL dollar-quoting uses $tag$ as delimiters. If the content contains
    the same delimiter (e.g., $$ or $AGE1$), it will break the query.
    This function finds a unique tag that doesn't conflict with the content.

    Args:
        s: The string to quote
        tag_prefix: Prefix for generating unique tags (default: "AGE")

    Returns:
        The dollar-quoted string with a unique tag, e.g., $AGE1$content$AGE1$

    Example:
        >>> _dollar_quote("hello")
        '$AGE1$hello$AGE1$'
        >>> _dollar_quote("$AGE1$ test")
        '$AGE2$$AGE1$ test$AGE2$'
        >>> _dollar_quote("$$$")  # Content with dollar signs
        '$AGE1$$$$$AGE1$'
        >>> _dollar_quote("ends with $AGE1")  # tail would merge with the tag
        '$AGE2$ends with $AGE1$AGE2$'
    """
    s = "" if s is None else str(s)
    for i in itertools.count(1):
        tag = f"{tag_prefix}{i}"
        wrapper = f"${tag}$"
        # `wrapper not in s` alone is not enough. The delimiter `$tag$` has a
        # one-character border ("$" is both its first and last char), so when
        # `s` ends with `$tag` (i.e. `wrapper` minus its trailing "$"), the
        # leading "$" of the appended closing wrapper completes a premature
        # `$tag$` at the seam, truncating the literal and leaking the rest as
        # raw SQL. Reject such a tag so the chosen delimiter cannot form across
        # the content/closing boundary either. See test_dollar_quote_*.
        if wrapper not in s and not s.endswith(wrapper[:-1]):
            return f"{wrapper}{s}{wrapper}"


# PostgreSQL's `name` type (NAMEDATALEN - 1). Graph and label names are stored
# as `name`, so anything longer is clipped on the way in and lookups have to
# clip the value they compare against.
_PG_NAME_MAX_BYTES = 63


def _is_valid_age_graph_name(name: str) -> bool:
    """Whether every Apache AGE version accepts ``name`` as a graph name.

    From AGE 1.6, create_vlabel() / create_elabel() take the graph name as
    cstring and reject one over 63 bytes with "graph name is invalid"; earlier
    versions take `name`, which PostgreSQL clips. AGE also rejects a name
    starting with a digit. AGE's minimum length (3) and full identifier pattern
    are not checked: the only caller passes names reduced to [A-Za-z0-9_] that
    end in the namespace, which satisfy both.
    """
    return len(name.encode("utf-8")) <= _PG_NAME_MAX_BYTES and not name[:1].isdigit()


# Which of the candidate graphs initialize() has already set up, i.e. given the
# "base" label. A clipped graph only holds legacy data if it has that label,
# which AGE 1.6+ rejects for the unclipped name: a failed startup there still
# leaves the empty clipped graph behind, without it. Every candidate must
# already fit in 63 bytes; a longer bind parameter cast to name raises 42622.
_INITIALIZED_GRAPHS_LOOKUP = (
    "SELECT g.name::text AS name FROM ag_catalog.ag_label l "
    "JOIN ag_catalog.ag_graph g ON l.graph = g.graphid "
    "WHERE g.name = ANY($1::name[]) AND l.name = 'base'"
)


def _postgres_auto_migrate(value: Any) -> bool:
    """Parse an explicit migration policy strictly; typos must never enable DDL."""
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized not in ENV_BOOL_TRUE_WORDS + ENV_BOOL_FALSE_WORDS:
        raise ValueError(
            "POSTGRES_AUTO_MIGRATE / [postgres] auto_migrate must be a boolean "
            "(true/false, yes/no, on/off, t/f, 1/0; blank means false)."
        )
    return normalized in ENV_BOOL_TRUE_WORDS


class PostgreSQLDB:
    def __init__(self, config: dict[str, Any], **kwargs: Any):
        self.auto_migrate = _postgres_auto_migrate(config.get("auto_migrate", True))
        self.host = config["host"]
        self.port = config["port"]
        self.user = config["user"]
        self.password = config["password"]
        self.database = config["database"]
        # One check for every PostgreSQL storage: they all take the
        # override from this shared client. POSTGRES_WORKSPACE (or the
        # config.ini value) may remap tenant data, never into the reserved
        # family the configuration container lives in.
        self.workspace = validate_workspace_override(
            "POSTGRES_WORKSPACE", config["workspace"]
        )
        self.max = int(config["max_connections"])
        self.increment = 1
        self.pool: Pool | None = None

        # SSL configuration
        self.ssl_mode = config.get("ssl_mode")
        self.ssl_cert = config.get("ssl_cert")
        self.ssl_key = config.get("ssl_key")
        self.ssl_root_cert = config.get("ssl_root_cert")
        self.ssl_crl = config.get("ssl_crl")

        # Vector configuration
        _ev = config.get("enable_vector", True)
        self.enable_vector = (
            _ev
            if isinstance(_ev, bool)
            else str(_ev).lower() in ("true", "1", "yes", "on")
        )  # True for backward compatibility, can be set to False to disable vector features
        self.vector_index_type = config.get("vector_index_type")
        # None = not probed yet; False = pgvector < 0.8 (no iterative scan GUC).
        # Probed once by configure_vector_extension, read per connection.
        self.iterative_scan_supported: bool | None = None
        self._iterative_scan_warned = False
        self.hnsw_m = config.get("hnsw_m")
        self.hnsw_ef = config.get("hnsw_ef")
        self.ivfflat_lists = config.get("ivfflat_lists")
        self.vchordrq_build_options = config.get("vchordrq_build_options")
        self.vchordrq_probes = config.get("vchordrq_probes")
        self.vchordrq_epsilon = config.get("vchordrq_epsilon")

        # Server settings
        self.server_settings = config.get("server_settings")

        # Statement LRU cache size (keep as-is, allow None for optional configuration)
        self.statement_cache_size = config.get("statement_cache_size")

        if self.user is None or self.password is None or self.database is None:
            raise ValueError("Missing database user, password, or database")

        # Guard concurrent pool resets
        self._pool_reconnect_lock = asyncio.Lock()
        # Single-flight state for _ensure_pool(): the number of finished
        # reconnect attempts, and the failure of the latest one (None if it
        # succeeded), so callers that waited on an attempt share its outcome.
        self._pool_connect_generation = 0
        self._pool_connect_failure: (
            tuple[Exception, types.TracebackType | None] | None
        ) = None

        # AGE graphs this process has already confirmed to exist.  Graph
        # creation is one-time DDL, not connection session state, so it must
        # not ride along on every AGE operation.
        self._ensured_age_graphs: set[str] = set()
        self._age_graph_ensure_lock = asyncio.Lock()

        self._transient_exceptions = TRANSIENT_DB_EXCEPTIONS

        # Connection retry configuration
        self.connection_retry_attempts = config["connection_retry_attempts"]
        self.connection_retry_backoff = config["connection_retry_backoff"]
        self.connection_retry_backoff_max = max(
            self.connection_retry_backoff,
            config["connection_retry_backoff_max"],
        )
        self.pool_close_timeout = config["pool_close_timeout"]
        logger.info(
            "PostgreSQL, Retry config: attempts=%s, backoff=%.1fs, backoff_max=%.1fs, pool_close_timeout=%.1fs",
            self.connection_retry_attempts,
            self.connection_retry_backoff,
            self.connection_retry_backoff_max,
            self.pool_close_timeout,
        )

    def _create_ssl_context(self) -> ssl.SSLContext | None:
        """Create SSL context based on configuration parameters."""
        if not self.ssl_mode:
            return None

        ssl_mode = self.ssl_mode.lower()

        # For simple modes that don't require custom context
        if ssl_mode in ["disable", "allow", "prefer", "require"]:
            if ssl_mode == "disable":
                return None
            elif ssl_mode in ["require", "prefer", "allow"]:
                # Return None for simple SSL requirement, handled in initdb
                return None

        # For modes that require certificate verification
        if ssl_mode in ["verify-ca", "verify-full"]:
            try:
                context = ssl.create_default_context(ssl.Purpose.SERVER_AUTH)

                # Configure certificate verification
                if ssl_mode == "verify-ca":
                    context.check_hostname = False
                elif ssl_mode == "verify-full":
                    context.check_hostname = True

                # Load root certificate if provided
                if self.ssl_root_cert:
                    if os.path.exists(self.ssl_root_cert):
                        context.load_verify_locations(cafile=self.ssl_root_cert)
                        logger.info(
                            f"PostgreSQL, Loaded SSL root certificate: {self.ssl_root_cert}"
                        )
                    else:
                        logger.warning(
                            f"PostgreSQL, SSL root certificate file not found: {self.ssl_root_cert}"
                        )

                # Load client certificate and key if provided
                if self.ssl_cert and self.ssl_key:
                    if os.path.exists(self.ssl_cert) and os.path.exists(self.ssl_key):
                        context.load_cert_chain(self.ssl_cert, self.ssl_key)
                        logger.info(
                            f"PostgreSQL, Loaded SSL client certificate: {self.ssl_cert}"
                        )
                    else:
                        logger.warning(
                            "PostgreSQL, SSL client certificate or key file not found"
                        )

                # Load certificate revocation list if provided
                if self.ssl_crl:
                    if os.path.exists(self.ssl_crl):
                        context.load_verify_locations(crlfile=self.ssl_crl)
                        logger.info(f"PostgreSQL, Loaded SSL CRL: {self.ssl_crl}")
                    else:
                        logger.warning(
                            f"PostgreSQL, SSL CRL file not found: {self.ssl_crl}"
                        )

                return context

            except Exception as e:
                logger.error(f"PostgreSQL, Failed to create SSL context: {e}")
                raise ValueError(f"SSL configuration error: {e}")

        # Unknown SSL mode
        logger.warning(f"PostgreSQL, Unknown SSL mode: {ssl_mode}, SSL disabled")
        return None

    async def initdb(self, *, reconnect: bool = False):
        """Create the connection pool and assign it to ``self.pool``.

        Startup calls it with the defaults: up to ``connection_retry_attempts``
        attempts with the configured backoff, and an ERROR log if all of them
        fail.

        ``reconnect=True`` is for ``_ensure_pool()`` only, which calls it while
        holding ``_pool_reconnect_lock``. It makes a single attempt, because
        ``_run_with_retry()`` owns the retries and their backoff, and a
        transient failure is logged at WARNING, because it will be retried.
        Never reset the pool from here: ``_reset_pool()`` takes the same lock.
        """
        # Prepare connection parameters
        connection_params = {
            "user": self.user,
            "password": self.password,
            "database": self.database,
            "host": self.host,
            "port": self.port,
            "min_size": 1,
            "max_size": self.max,
        }

        # Only add statement_cache_size if it's configured
        if self.statement_cache_size is not None:
            connection_params["statement_cache_size"] = int(self.statement_cache_size)
            logger.info(
                f"PostgreSQL, statement LRU cache size set as: {self.statement_cache_size}"
            )

        # Add SSL configuration if provided
        ssl_context = self._create_ssl_context()
        if ssl_context is not None:
            connection_params["ssl"] = ssl_context
            logger.info("PostgreSQL, SSL configuration applied")
        elif self.ssl_mode:
            # Handle simple SSL modes without custom context
            if self.ssl_mode.lower() in ["require", "prefer"]:
                connection_params["ssl"] = True
            elif self.ssl_mode.lower() == "disable":
                connection_params["ssl"] = False
            logger.info(f"PostgreSQL, SSL mode set to: {self.ssl_mode}")

        # Add server settings if provided
        if self.server_settings:
            try:
                settings = {}
                # The format is expected to be a query string, e.g., "key1=value1&key2=value2"
                pairs = self.server_settings.split("&")
                for pair in pairs:
                    if "=" in pair:
                        key, value = pair.split("=", 1)
                        settings[key] = value
                if settings:
                    connection_params["server_settings"] = settings
                    logger.info(f"PostgreSQL, Server settings applied: {settings}")
            except Exception as e:
                logger.warning(
                    f"PostgreSQL, Failed to parse server_settings: {self.server_settings}, error: {e}"
                )

        wait_strategy = (
            wait_exponential(
                multiplier=self.connection_retry_backoff,
                min=self.connection_retry_backoff,
                max=self.connection_retry_backoff_max,
            )
            if self.connection_retry_backoff > 0
            else wait_fixed(0)
        )

        async def _init_connection(connection: asyncpg.Connection) -> None:
            """Initialize each new connection with pgvector codec and VCHORDRQ session params.

            Called once per physical connection creation (not on pool reuse).
            register_vector is a Python-level codec registration that survives
            asyncpg's RESET ALL; VCHORDRQ GUCs do not — they are re-applied in
            _reset_connection after each pool release.
            """
            if self.enable_vector:
                if not pm.is_installed("pgvector"):
                    pm.install("pgvector")
                from pgvector.asyncpg import register_vector  # type: ignore

                await register_vector(connection)
            if self.enable_vector and self.vector_index_type == "VCHORDRQ":
                await self.configure_vchordrq(connection)

        async def _reset_connection(connection: asyncpg.Connection) -> None:
            """Run the default asyncpg cleanup, then re-apply VCHORDRQ session GUCs.

            When a custom reset= callback is registered with create_pool(), asyncpg
            calls Connection._reset() (private — clears listeners and rolls back open
            transactions if any) and then this function.  It does NOT call the public
            Connection.reset(), which is the method that calls _reset() and then
            executes the cleanup query returned by get_reset_query() — the exact SQL
            depends on detected server capabilities and typically includes
            pg_advisory_unlock_all(), CLOSE ALL, UNLISTEN *, and RESET ALL.

            We must therefore run that cleanup ourselves via get_reset_query() before
            restoring VCHORDRQ GUCs.  Skipping this step leaks session state across
            pool checkouts — for example configure_age() sets search_path and that
            modified path would persist into the next non-AGE connection checkout.

            register_vector is NOT repeated here: it is a Python-side encoder/decoder
            registration on the asyncpg Connection object and is unaffected by RESET ALL.
            Note that set_type_codec() clears the statement cache, which is naturally
            repopulated on subsequent queries.
            """
            try:
                # Run the default cleanup that asyncpg would otherwise handle.
                reset_query = connection.get_reset_query()
                if reset_query:
                    await connection.execute(reset_query)
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Pool reset cleanup query failed — connection "
                    f"will be terminated and removed from pool: {e}"
                )
                raise

            # RESET ALL clears session GUCs; restore VCHORDRQ values afterward.
            if self.enable_vector and self.vector_index_type == "VCHORDRQ":
                try:
                    await self.configure_vchordrq(connection)
                except asyncpg.exceptions.UndefinedObjectError:
                    logger.error(
                        f"[{self.workspace}] VCHORDRQ extension is not installed. "
                        "Install the extension or set vector_index_type to a supported value. "
                        "Connection will be terminated and removed from pool."
                    )
                    raise
                except asyncpg.exceptions.InvalidParameterValueError as e:
                    logger.error(
                        f"[{self.workspace}] Invalid VCHORDRQ GUC parameter — "
                        f"check vchordrq_probes and vchordrq_epsilon config. "
                        f"Connection will be terminated: {e}"
                    )
                    raise
                except Exception as e:
                    logger.error(
                        f"[{self.workspace}] VCHORDRQ session configuration failed "
                        f"after pool reset — connection will be terminated: {e}"
                    )
                    raise

        async def _create_pool_once() -> None:
            # STEP 1: Bootstrap - ensure vector extension exists BEFORE pool creation.
            # On a fresh database, register_vector() in _init_connection will fail
            # if the vector extension doesn't exist yet, because the 'vector' type
            # won't be found in pg_catalog. We must create the extension first
            # using a standalone bootstrap connection.
            # Skip this step if vector support is not enabled.
            if self.enable_vector:
                bootstrap_conn = await asyncpg.connect(
                    user=self.user,
                    password=self.password,
                    database=self.database,
                    host=self.host,
                    port=self.port,
                    ssl=connection_params.get("ssl"),
                )
                try:
                    await self.configure_vector_extension(bootstrap_conn)
                finally:
                    await bootstrap_conn.close()

            # STEP 2: Now safe to create pool with register_vector callback.
            # The vector extension is guaranteed to exist at this point (if enabled).
            pool = await asyncpg.create_pool(
                **connection_params,
                init=_init_connection,  # register pgvector codec on new connections
                reset=_reset_connection,  # re-apply VCHORDRQ GUCs after RESET ALL
            )  # type: ignore
            self.pool = pool

        try:
            async for attempt in AsyncRetrying(
                stop=stop_after_attempt(
                    1 if reconnect else self.connection_retry_attempts
                ),
                retry=retry_if_exception_type(self._transient_exceptions),
                wait=wait_strategy,
                before_sleep=self._log_transient_failure,
                reraise=True,
            ):
                with attempt:
                    await _create_pool_once()

            ssl_status = "with SSL" if connection_params.get("ssl") else "without SSL"
            logger.info(
                f"PostgreSQL, Connected to database at {self.host}:{self.port}/{self.database} {ssl_status}"
            )
        except Exception as e:
            if reconnect and isinstance(e, self._transient_exceptions):
                logger.warning(
                    f"PostgreSQL, Failed to reconnect database at {self.host}:{self.port}/{self.database}, Got:{e!r}"
                )
            else:
                logger.error(
                    f"PostgreSQL, Failed to connect database at {self.host}:{self.port}/{self.database}, Got:{e}"
                )
            raise

    async def _ensure_pool(self) -> None:
        """Ensure the connection pool is initialised.

        Single-flight: a caller that waited on the lock while another caller's
        reconnect attempt ran gets that attempt's outcome instead of making an
        attempt of its own, so N concurrent requests during an outage cost one
        connect attempt per round rather than N attempts made one after another.
        A caller that arrives after an attempt finished always makes its own.
        """
        if self.pool is not None:
            return
        generation = self._pool_connect_generation
        async with self._pool_reconnect_lock:
            if self.pool is not None:
                return
            # Bind no local to the stored failure on the path that connects: a
            # new failure's traceback keeps this frame alive, so such a local
            # would chain every failure of an outage, and their callers'
            # frames, together until a reconnect succeeds.
            if (
                generation != self._pool_connect_generation
                and self._pool_connect_failure is not None
            ):
                exc, tb = self._pool_connect_failure
                raise exc.with_traceback(tb)
            try:
                await self.initdb(reconnect=True)
            except Exception as exc:
                self._pool_connect_failure = (exc, exc.__traceback__)
                self._pool_connect_generation += 1
                raise
            self._pool_connect_failure = None
            self._pool_connect_generation += 1

    async def _reset_pool(self, failed_pool: Pool | None = None) -> None:
        async with self._pool_reconnect_lock:
            if failed_pool is not None and self.pool is not failed_pool:
                return
            if self.pool is not None:
                try:
                    await asyncio.wait_for(
                        self.pool.close(), timeout=self.pool_close_timeout
                    )
                except asyncio.TimeoutError:
                    logger.error(
                        "PostgreSQL, Timed out closing connection pool after %.2fs",
                        self.pool_close_timeout,
                    )
                except Exception as close_error:  # pragma: no cover - defensive logging
                    logger.warning(
                        f"PostgreSQL, Failed to close existing connection pool cleanly: {close_error!r}"
                    )
            self.pool = None

    async def _log_transient_failure(self, retry_state: RetryCallState) -> None:
        exc = retry_state.outcome.exception() if retry_state.outcome else None
        # Report the limit of the retry loop that is running, not the config.
        max_attempts = getattr(
            retry_state.retry_object.stop,
            "max_attempt_number",
            self.connection_retry_attempts,
        )
        logger.warning(
            "PostgreSQL transient connection issue on attempt %s/%s: %r",
            retry_state.attempt_number,
            max_attempts,
            exc,
        )

    async def _run_with_retry(
        self,
        operation: Callable[[asyncpg.Connection], Awaitable[T]],
        *,
        with_age: bool = False,
        graph_name: str | None = None,
        timing_label: str | None = None,
    ) -> T:
        """
        Execute a database operation with automatic retry for transient failures.

        Args:
            operation: Async callable that receives an active connection.
            with_age: Whether to configure Apache AGE on the connection.
            graph_name: AGE graph name; required when with_age is True.

        Returns:
            The result returned by the operation.

        Raises:
            Exception: Propagates the last error if all retry attempts fail or a non-transient error occurs.
        """
        wait_strategy = (
            wait_exponential(
                multiplier=self.connection_retry_backoff,
                min=self.connection_retry_backoff,
                max=self.connection_retry_backoff_max,
            )
            if self.connection_retry_backoff > 0
            else wait_fixed(0)
        )
        pool: Pool | None = None

        async def _before_sleep(retry_state: RetryCallState) -> None:
            await self._log_transient_failure(retry_state)
            if pool is not None:
                await self._reset_pool(pool)

        async for attempt in AsyncRetrying(
            stop=stop_after_attempt(self.connection_retry_attempts),
            retry=retry_if_exception_type(self._transient_exceptions),
            wait=wait_strategy,
            before_sleep=_before_sleep,
            reraise=True,
        ):
            with attempt:
                pool = None
                await self._ensure_pool()
                pool = self.pool
                assert pool is not None
                if timing_label:
                    pool_snapshot_before = self._get_pool_snapshot()
                    performance_timing_log(
                        "[%s] pool.acquire waiting %s",
                        timing_label,
                        pool_snapshot_before,
                    )
                acquire_start = time.perf_counter()
                async with pool.acquire() as connection:
                    acquire_elapsed = time.perf_counter() - acquire_start
                    if timing_label:
                        pool_snapshot_after = self._get_pool_snapshot()
                        performance_timing_log(
                            "[%s] pool.acquire completed in %.4fs %s",
                            timing_label,
                            acquire_elapsed,
                            pool_snapshot_after,
                        )
                    if with_age and graph_name:
                        await self.configure_age(connection, graph_name)
                    elif with_age and not graph_name:
                        raise ValueError("Graph name is required when with_age is True")
                    return await operation(connection)

    def _get_pool_snapshot(self) -> str:
        """Best-effort snapshot of asyncpg pool state for diagnostics.

        Uses asyncpg private attributes defensively; if a field is unavailable in the
        installed asyncpg version, return '?' for that metric instead of failing.
        """
        pool = self.pool
        if pool is None:
            return "pool_state=uninitialized"

        holders = getattr(pool, "_holders", None)
        queue = getattr(pool, "_queue", None)
        max_size = getattr(pool, "_maxsize", None)
        min_size = getattr(pool, "_minsize", None)

        total_holders = len(holders) if holders is not None else "?"
        idle_count: int | str = "?"
        acquired_count: int | str = "?"

        if holders is not None:
            idle_count = 0
            acquired_count = 0
            for holder in holders:
                # asyncpg holder uses _in_use Future/Event-like marker; treat present value as acquired
                in_use_marker = getattr(holder, "_in_use", None)
                if in_use_marker:
                    acquired_count += 1
                else:
                    idle_count += 1

        waiting_count: int | str = "?"
        if queue is not None:
            getters = getattr(queue, "_getters", None)
            if getters is not None:
                waiting_count = len(getters)

        return (
            f"pool_state[min={min_size}, max={max_size}, holders={total_holders}, "
            f"acquired={acquired_count}, idle={idle_count}, waiting={waiting_count}]"
        )

    async def configure_vector_extension(self, connection: asyncpg.Connection) -> None:
        """Provision pgvector, or require an existing extension in No-DDL mode.

        When vector_index_type is HNSW_HALFVEC, validates that pgvector >= 0.7.0
        (required for halfvec support) and raises RuntimeError if older.
        """
        if getattr(self, "auto_migrate", True):
            try:
                await connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
                logger.info("PostgreSQL, VECTOR extension enabled")
            except Exception as e:
                logger.warning(f"Could not create VECTOR extension: {e}")
                # Preserve the automatic mode's existing best-effort behavior.
                return
        else:
            row = await connection.fetchrow(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
            if not row or not row["extversion"]:
                raise PostgresSchemaProvisioningError(
                    "POSTGRES_AUTO_MIGRATE=false: PGVectorStorage requires the vector "
                    "extension. Have an administrator install pgvector in this database."
                    " See docs/PostgreSQLNoDDL.md."
                )
            if self.vector_index_type == "VCHORDRQ":
                extension = await connection.fetchrow(
                    "SELECT extversion FROM pg_extension WHERE extname = 'vchord'"
                )
                if not extension:
                    raise PostgresSchemaProvisioningError(
                        "POSTGRES_AUTO_MIGRATE=false: VCHORDRQ requires the vchord "
                        "extension. Have an administrator install VectorChord."
                        " See docs/PostgreSQLNoDDL.md."
                    )

        if getattr(self, "vector_index_type", None) == "HNSW_HALFVEC":
            row = await connection.fetchrow(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
            if not row or not row["extversion"]:
                raise RuntimeError(
                    "POSTGRES_VECTOR_INDEX_TYPE=HNSW_HALFVEC requires the pgvector "
                    "extension. Ensure it is installed and CREATE EXTENSION vector succeeded."
                )
            raw_version = row["extversion"]
            try:
                parts = [int(p) for p in str(raw_version).split(".")[:3]]
                while len(parts) < 3:
                    parts.append(0)
                version_tuple = (parts[0], parts[1], parts[2])
            except (ValueError, IndexError):
                raise RuntimeError(
                    f"Could not parse pgvector version {raw_version!r}. "
                    "HNSW_HALFVEC requires pgvector >= 0.7.0."
                ) from None
            if version_tuple < (0, 7, 0):
                raise RuntimeError(
                    f"POSTGRES_VECTOR_INDEX_TYPE=HNSW_HALFVEC requires pgvector >= 0.7.0, "
                    f"but installed version is {raw_version}. Upgrade the pgvector extension "
                    "or use a different index type (e.g. HNSW with embeddings <= 2000 dimensions)."
                )

        await self._probe_iterative_scan_support(connection)

    async def _probe_iterative_scan_support(
        self, connection: asyncpg.Connection
    ) -> None:
        """Record whether pgvector has iterative index scans (>= 0.8.0).

        Never fatal. An unreadable version leaves the flag ``None``, and the
        ``SET LOCAL`` is then still attempted. Why the version, not a failed
        ``SET``, decides: docs/design/PgVectorFilteredSearch.md.
        """
        if getattr(self, "vector_index_type", None) not in _ITERATIVE_SCAN_SQL:
            return
        try:
            row = await connection.fetchrow(
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
            )
            match = re.match(r"(\d+)\.(\d+)", str(row["extversion"])) if row else None
        except Exception as exc:  # noqa: BLE001 - never fatal, see docstring
            logger.debug(f"PostgreSQL, pgvector version probe skipped: {exc}")
            return
        if match is None:
            return
        supported = (int(match.group(1)), int(match.group(2))) >= (0, 8)
        self.iterative_scan_supported = supported
        if not supported:
            logger.warning(
                f"PostgreSQL, pgvector {row['extversion']} has no "
                "iterative index scan (needs >= 0.8.0): a workspace holding a "
                "minority of the rows in a shared vector table can get no "
                "dense-search results. Upgrade pgvector."
            )

    @staticmethod
    async def configure_age_extension(connection: asyncpg.Connection) -> None:
        """Refuse AGE versions known to break PGGraphStorage, then create the extension.

        AGE 1.8.0 changed Cypher ``id()`` to return ``graphid``. That breaks
        ``get_knowledge_graph`` twice over: the labelled branch fails on the
        ``graphid`` -> ``bigint`` column cast, and the wildcard branch segfaults the
        backend, taking the whole instance through crash recovery. The wildcard is
        what the WebUI issues by default, so this is refused at startup rather than
        left to surface as an instance-wide crash on the first graph request.

        See https://github.com/apache/age/issues/2500.
        """
        # Read before the catalog lookup, so that the override also covers a lookup that
        # itself fails; otherwise that one path would be an unbypassable startup failure.
        override_set = get_env_value(AGE_ALLOW_UNSUPPORTED_ENV, False, bool)

        # Decide before creating. CREATE EXTENSION writes pg_extension.extversion, and
        # AGE ships no downgrade script, so creating first would leave every refused
        # startup with a version the operator cannot lower again -- see the stale-catalog
        # paragraph below for what that state costs them.
        installed_raw: Any = None
        available_raw: Any = None
        version_known = True
        # Tracked separately from available_raw for the same reason _parse_age_version has
        # a sentinel: "the view said nothing" and "the view could not be read" are
        # different states, and collapsing them into None would let a failed lookup pass
        # for evidence that AGE is absent.
        available_unreadable = False
        # Two states set available_unreadable -- the view raised, or it named 'age' with a
        # NULL default_version -- and they are the same decision but not the same fact.
        # Kept apart so the operator-facing text never reports an error that did not
        # happen. Only read when available_unreadable is True.
        #
        # Deliberately initialised to None rather than to either state's wording: a default
        # that reads as one of the two states would let a future third writer set the flag
        # without setting these, and the operator would then be told about an error that
        # did not happen -- the exact failure this pair exists to prevent. With None, every
        # site that sets the flag must supply the value, so the omission cannot pass
        # silently.
        available_unreadable_reason: str | None = None
        available_unreadable_display: str | None = None

        try:
            installed_raw = await connection.fetchval(AGE_INSTALLED_SQL)
        except Exception as e:
            if isinstance(e, TRANSIENT_DB_EXCEPTIONS):
                # Checked before the override, because a connection blip is not a
                # version-determination outcome at all: the server never got to answer.
                # The override exists to tolerate an unsupported or undeterminable
                # version, not to turn a blip into a silently skipped safety gate -- with
                # the opposite order the blip would be swallowed and the retry below
                # would never happen.
                #
                # Propagate it unwrapped so that the _run_with_retry wrapping this call
                # can recognise and retry it -- wrapping it in RuntimeError would make a
                # transient startup blip a permanent startup failure.
                #
                # A statement or lock timeout (QueryCanceledError) is not in that tuple,
                # so it refuses instead of retrying. Deliberate: the tuple is what
                # _run_with_retry uses everywhere else in this file, and this gate is not
                # the place to redefine cluster-wide retry policy. The override covers the
                # case, and the catalog read is a cheap unlocked lookup, so a timeout there
                # means the server is in no state to be answering for the AGE version
                # anyway.
                raise
            if override_set:
                # Names the consequence rather than deferring to the generic
                # could-not-determine wording: version_known = False skips the available
                # lookup entirely, so unlike every other override state the gate ends up
                # having seen nothing at all, and the CREATE EXTENSION below still runs.
                # Says nothing about whether 'age' is registered here -- that is precisely
                # what the failed lookup did not establish.
                logger.warning(
                    f"PostgreSQL, could not determine the Apache AGE version ({e}), but "
                    f"{AGE_ALLOW_UNSUPPORTED_ENV} is set, so PGGraphStorage is starting "
                    "anyway. The available-version lookup is skipped in this state, so "
                    "nothing has inspected the Apache AGE that CREATE EXTENSION may be "
                    "about to install. If that AGE is 1.8.0 or newer, a single "
                    "get_knowledge_graph request may take the whole PostgreSQL instance "
                    "through crash recovery."
                )
                version_known = False
            else:
                raise RuntimeError(
                    f"Could not determine the Apache AGE version ({e}). PGGraphStorage "
                    "needs it in order to reject versions that crash the PostgreSQL backend "
                    "(https://github.com/apache/age/issues/2500). Set "
                    f"{AGE_ALLOW_UNSUPPORTED_ENV}=true to start anyway, at your own risk."
                ) from e

        if version_known:
            try:
                # fetchrow, not fetchval: default_version is NULLABLE, so fetchval returns
                # None both for "no row" and for "a row whose value is NULL". Those are
                # opposite facts -- 'age' absent from the extension path, versus an
                # age.control that is on disk (so age.so may be too) but names no version
                # -- and collapsing them lets a present-but-unversioned AGE read as absent.
                available_row = await connection.fetchrow(AGE_AVAILABLE_SQL)
            except Exception as e:
                if isinstance(e, TRANSIENT_DB_EXCEPTIONS):
                    raise
                # Anything else here is the sharedir view failing over a control file that
                # need not be AGE's, which is no evidence about AGE either way -- but it
                # is also no evidence that AGE is absent, and pg_extension cannot stand in
                # for it because extversion does not move when the binaries are swapped.
                # The flag below therefore does two things: it keeps this from being read
                # as "AGE is absent", and it makes the version undeterminable rather than
                # letting pg_extension decide alone.
                logger.warning(
                    "PostgreSQL, could not read the available Apache AGE version from "
                    f"pg_available_extensions ({e}); the version cannot be confirmed from "
                    "pg_extension alone, because it does not track the loaded binaries."
                )
                available_unreadable = True
                available_unreadable_reason = (
                    "pg_available_extensions could not be read"
                )
                available_unreadable_display = "<lookup failed>"
            else:
                if available_row is None:
                    # No control file for 'age' anywhere on the extension path, so the
                    # view genuinely has nothing to say: AGE is absent.
                    available_raw = None
                elif available_row["default_version"] is None:
                    # age.control is on disk -- so age.so may well be too -- but the file
                    # names no version. Present-and-unreadable, not absent: pg_extension
                    # must not decide alone, because extversion cannot see a binary swap.
                    available_unreadable = True
                    available_unreadable_reason = "pg_available_extensions names 'age' but reports no version for it"
                    available_unreadable_display = "<no version reported>"
                else:
                    available_raw = available_row["default_version"]

        if installed_raw is None and available_unreadable:
            # Not the nothing-to-gate state below: 'age' is merely absent from
            # pg_extension, and the one source that could have reported an AGE sitting on
            # disk gave no usable answer. Falling through would CREATE EXTENSION -- and
            # register whatever version is there -- without the gate ever having seen it,
            # which is precisely the crash this function exists to prevent.
            if not override_set:
                # Refusing outright would be wrong too: nothing here is evidence of an
                # unsupported version. So neither create nor refuse; leave the database as
                # it was found.
                logger.warning(
                    "PostgreSQL, the Apache AGE version could not be determined because "
                    f"{available_unreadable_reason}, and 'age' is not registered "
                    "in this database. Skipping CREATE EXTENSION so that the gate does not "
                    "install an AGE version it never checked. Set "
                    f"{AGE_ALLOW_UNSUPPORTED_ENV}=true to create it anyway, at your own risk."
                )
                return
            # Named separately from the generic could-not-determine warning below, because
            # the consequence is not the generic one: everywhere else the override starts a
            # deployment against an AGE that is already there, while here CREATE EXTENSION
            # is about to install one that nothing has looked at.
            logger.warning(
                "PostgreSQL, 'age' is not registered in this database and "
                f"{available_unreadable_reason}, so the version of any Apache AGE on disk "
                f"is unknown, but {AGE_ALLOW_UNSUPPORTED_ENV} is set, so CREATE EXTENSION "
                "is installing it without the gate having seen it. If that AGE is 1.8.0 or "
                "newer, a single get_knowledge_graph request may take the whole PostgreSQL "
                "instance through crash recovery."
            )
            # This warning has already named the consequence for this state, so suppress
            # the generic one: the branches below are all guarded on version_known.
            version_known = False

        if (
            version_known
            and installed_raw is None
            and available_raw is None
            and not available_unreadable
        ):
            # Neither catalog names 'age': the extension is not on disk and not registered
            # in this database, so no ag_catalog functions exist to call, no age.so gets
            # loaded, and there is nothing to gate.
            # Logged at INFO, not DEBUG: this is the one state in which the gate proceeds
            # without having checked anything, so it must be visible at the default level.
            logger.info(
                "PostgreSQL, no Apache AGE version check was performed: neither "
                "pg_available_extensions nor pg_extension names 'age', so AGE is not "
                "installed on this server and there is nothing to gate"
            )
        elif version_known:
            # Rendered distinctly from `available=None`: an operator reading this needs to
            # see that no version came back, not that the view answered "absent" -- and
            # which of the two it was, since a lookup that raised and a control file that
            # names no version call for different things to go and look at.
            available_found = (
                available_unreadable_display
                if available_unreadable
                else repr(available_raw)
            )
            found = f"installed={installed_raw!r} available={available_found}"
            installed_parsed = _parse_age_version(installed_raw)
            # A source that gave no usable answer -- the lookup raised, or the row named no
            # version -- is not a source that said nothing, so it gets the same sentinel as
            # a value we could not parse. pg_available_extensions is
            # the source that tracks the binaries; pg_extension.extversion cannot see a
            # binary swap, so letting it decide alone here would start a deployment whose
            # loaded age.so was never checked. Fail closed instead -- the override still
            # covers this state, as it does every other refusal.
            available_parsed = (
                _AGE_VERSION_UNPARSEABLE
                if available_unreadable
                else _parse_age_version(available_raw)
            )
            candidates = (installed_parsed, available_parsed)
            parsed = [c for c in candidates if isinstance(c, tuple)]

            # The higher of the two decides: a stale catalog must not mask newer binaries.
            # An unreadable sibling source cannot make the situation safer, so a version we
            # can read and know to be unsupported is reported as such before anything else.
            if parsed and max(parsed) >= AGE_FIRST_UNSUPPORTED_VERSION:
                raw_version = ".".join(str(p) for p in max(parsed))
                unsupported = ".".join(str(p) for p in AGE_FIRST_UNSUPPORTED_VERSION)
                if override_set:
                    logger.warning(
                        f"PostgreSQL, Apache AGE {raw_version} ({found}) is known to break "
                        f"PGGraphStorage's graph queries, but {AGE_ALLOW_UNSUPPORTED_ENV} is set, "
                        "so the check is being skipped. A single graph request may take the whole "
                        "PostgreSQL instance through crash recovery."
                    )
                else:
                    message = (
                        f"Apache AGE {raw_version} is not supported by PGGraphStorage ({found}): from "
                        f"{unsupported} onward, get_knowledge_graph fails, and a graph query can terminate "
                        "the PostgreSQL backend with SIGSEGV and take the whole instance through crash "
                        "recovery (https://github.com/apache/age/issues/2500). Verified good: AGE 1.7.0. "
                    )
                    if (
                        isinstance(installed_parsed, tuple)
                        and installed_parsed >= AGE_FIRST_UNSUPPORTED_VERSION
                        and isinstance(available_parsed, tuple)
                        and available_parsed < AGE_FIRST_UNSUPPORTED_VERSION
                    ):
                        # The generic remedies are assembled only in the other cells,
                        # because neither one applies here: pinning is what produced this
                        # state, and the override would start a deployment whose graph
                        # reads all fail. Offering them and then withdrawing them, as the
                        # text used to, reads as a contradiction to the operator.
                        message += (
                            "Here pg_extension records the newer AGE script while age.control "
                            "reports the older one, so the older library is what loads: AGE is "
                            "then non-functional rather than crash-prone. Writes still go through "
                            "-- CREATE ... RETURN n succeeds -- but every MATCH fails with 'ag "
                            "function does not exist' because the newer script declares functions "
                            "the older library does not export, so nothing can be read back. "
                            "ALTER EXTENSION age UPDATE cannot repair this -- AGE ships no "
                            "downgrade script, so extversion cannot be lowered, and "
                            f"{AGE_ALLOW_UNSUPPORTED_ENV}=true only starts a deployment in that "
                            "same read-broken state. The ways out are to restore the newer "
                            "binaries, which PGGraphStorage will then refuse as unsupported, to "
                            "DROP EXTENSION age CASCADE and recreate the graph, or to switch "
                            "LIGHTRAG_GRAPH_STORAGE to PGTableGraphStorage, which needs no "
                            "PostgreSQL extension."
                        )
                    else:
                        message += (
                            "Pin AGE to a verified version, or switch LIGHTRAG_GRAPH_STORAGE to "
                            "PGTableGraphStorage, which needs no PostgreSQL extension. If installed and "
                            "available differ above, the binaries were swapped under an existing data "
                            "directory without ALTER EXTENSION age UPDATE; the loaded binaries are what runs. "
                            "AGE also reports its version per release rather than per commit, so a build that "
                            f"fixes the crash may still report {raw_version}; set "
                            f"{AGE_ALLOW_UNSUPPORTED_ENV}=true to run against such a build at your own risk."
                        )
                    raise RuntimeError(message)

            # Either nothing parsed, or one source is present but unreadable. An unverified
            # version is not a safe one, so fail closed even when the sibling looks fine.
            elif any(c is _AGE_VERSION_UNPARSEABLE for c in candidates) or not parsed:
                if override_set:
                    logger.warning(
                        f"PostgreSQL, could not determine the Apache AGE version ({found}), "
                        f"but {AGE_ALLOW_UNSUPPORTED_ENV} is set, so PGGraphStorage is "
                        "starting anyway."
                    )
                else:
                    raise RuntimeError(
                        f"Could not determine the Apache AGE version ({found}). PGGraphStorage "
                        "needs it in order to reject versions that crash the PostgreSQL backend "
                        "(https://github.com/apache/age/issues/2500). Set "
                        f"{AGE_ALLOW_UNSUPPORTED_ENV}=true to start anyway, at your own risk."
                    )

        try:
            await connection.execute("CREATE EXTENSION IF NOT EXISTS AGE CASCADE")  # type: ignore
            logger.info("PostgreSQL, AGE extension enabled")
        except Exception as e:
            # Non-fatal, as before: the system may run without AGE. On a server that has
            # never had it this is where the pre-existing 'extension "age" is not
            # available' lands, which is why the no-AGE path above falls through to here
            # rather than returning.
            logger.warning(f"Could not create AGE extension: {e}")

    async def configure_age(
        self, connection: asyncpg.Connection, graph_name: str
    ) -> None:
        """Prepare a pooled connection for Apache AGE access.

        AGE must be loaded in each physical connection before any Cypher query;
        never cache library initialization per process. Reapply ``search_path``
        on every checkout because pool release resets it. Only graph existence
        is cached by :meth:`_ensure_age_graph`.

        The ``agtype`` literal is what loads AGE: its type input function pulls
        in ``age.so`` with ordinary privileges and is a no-op when AGE is
        preloaded. Do not replace it with ``LOAD 'age'``, which requires
        superuser and breaks managed deployments that preload AGE for a
        non-superuser role.
        """
        await connection.execute(  # type: ignore
            'SET search_path = ag_catalog, "$user", public; '
            "SELECT 'null'::ag_catalog.agtype"
        )
        await self._ensure_age_graph(connection, graph_name)

    async def _ensure_age_graph(
        self, connection: asyncpg.Connection, graph_name: str
    ) -> None:
        """Create the AGE graph if it does not exist, at most once per process.

        Steady state is a set membership test and no SQL at all.  On a miss the
        graph is looked up in ``ag_catalog.ag_graph`` and ``create_graph()`` is
        only issued when it is genuinely absent, so a running server stops
        producing "graph already exists" errors entirely.

        Apache AGE takes no lock before its own existence check (see
        ``create_graph_internal`` upstream), so concurrent first-time creation
        can still race past the lookup.  Both known outcomes are tolerated:

        - ``InvalidSchemaNameError`` (3F000) — AGE reports "graph already
          exists" with ``ERRCODE_UNDEFINED_SCHEMA``.
        - ``UniqueViolationError`` (23505) — the loser of the ``ag_graph``
          name index race.

        The graph is recorded as ensured only once it is known to exist.  A
        transient failure must leave the cache untouched, otherwise a graph
        that was never created would be assumed present for the lifetime of
        the process and every later operation would fail with 3F000.
        """
        if graph_name in self._ensured_age_graphs:
            return

        async with self._age_graph_ensure_lock:
            # A concurrent task may have ensured the graph while we waited.
            if graph_name in self._ensured_age_graphs:
                return

            # The parameter has to be truncated the same way the stored value
            # was.  PostgreSQL's `name` type holds 63 bytes, and create_graph()
            # below passes the name as a literal, which PostgreSQL silently
            # clips -- so a workspace long enough to overflow is stored clipped
            # and would never match an untruncated comparison.  Casting the
            # bind parameter straight to `name` is not an option: for a
            # parameter (unlike a literal) PostgreSQL raises 42622
            # "identifier too long" instead of clipping.  left() is safe
            # because _get_workspace_graph_name() reduces the name to
            # [A-Za-z0-9_], where one character is one byte.
            exists = await connection.fetchval(  # type: ignore
                "SELECT 1 FROM ag_catalog.ag_graph "
                f"WHERE name = left($1, {_PG_NAME_MAX_BYTES})::name",
                graph_name,
            )
            if exists is None:
                try:
                    await connection.execute(  # type: ignore
                        f"select create_graph('{graph_name}')"
                    )
                    logger.info(f"PostgreSQL, AGE graph created: {graph_name}")
                except (
                    asyncpg.exceptions.InvalidSchemaNameError,
                    asyncpg.exceptions.UniqueViolationError,
                ) as e:
                    # Lost the creation race: the graph exists now, which is
                    # all this method promises.
                    logger.debug(
                        "PostgreSQL, AGE graph %s concurrently created elsewhere: %r",
                        graph_name,
                        e,
                    )

            self._ensured_age_graphs.add(graph_name)

    def iterative_scan_statement(self) -> str | None:
        """Return the ``SET LOCAL`` that lets a filtered ANN scan keep going.

        ``None`` means nothing to apply: an index type this does not cover
        (VCHORDRQ), or pgvector < 0.8.

        Rules:

        * Apply it only through ``_fetch_with_iterative_scan``, in the query's
          own transaction. Never as a session ``SET`` and never after a
          ``LOAD 'vector'``.
        * IVFFLAT yields ``relaxed_order`` rows: its query must go through
          ``_with_distance_resort``.
        * This is a mitigation, not a guarantee; the scan stays bounded.

        Mechanism, measurements and residual cases:
        docs/design/PgVectorFilteredSearch.md.
        """
        if getattr(self, "iterative_scan_supported", None) is False:
            return None  # reported once at startup by the version probe
        return _ITERATIVE_SCAN_SQL.get(getattr(self, "vector_index_type", None))

    def ef_search_statement(self, top_k: int | None) -> str | None:
        """Return the statement that widens an HNSW scan to ``top_k`` candidates.

        ``None`` means nothing to apply: a non-HNSW index type, or no positive
        ``top_k``.

        Rules:

        * It only ever raises ``hnsw.ef_search`` for the query's own
          transaction: the value in force (an operator's ``ALTER ROLE`` /
          ``POSTGRES_SERVER_SETTINGS`` setting, else pgvector's default 40) is
          kept when it is already larger.
        * ``top_k`` is capped at 1000, the largest value the GUC accepts; a
          larger ``top_k`` relies on the iterative scan for the remaining rows.
        * Apply it only through ``_fetch_with_iterative_scan``.

        Why: docs/design/PgVectorFilteredSearch.md#hnsw-candidate-list-ef_search.
        """
        if getattr(self, "vector_index_type", None) not in _HNSW_INDEX_TYPES:
            return None
        if top_k is None or int(top_k) <= 0:
            return None
        wanted = min(int(top_k), _PGVECTOR_MAX_EF_SEARCH)
        return (
            "SELECT set_config('hnsw.ef_search', GREATEST(COALESCE(NULLIF("
            "current_setting('hnsw.ef_search', true), '')::int, "
            f"{_PGVECTOR_DEFAULT_EF_SEARCH}), {wanted})::text, true)"
        )

    async def _fetch_with_iterative_scan(
        self,
        connection: asyncpg.Connection,
        sql: str,
        params: tuple,
        top_k: int | None = None,
    ) -> list:
        """Fetch ``sql`` in a transaction that first applies the scan settings.

        The settings are ``iterative_scan_statement()`` and, for an HNSW index,
        ``ef_search_statement(top_k)``; both are sent in one round trip.

        Best-effort: a failing setting (aborting only its own transaction) is
        logged once and the query runs without either setting, as it did
        before. A failure of the query itself is re-raised: this helper adds
        no fallback and no retry of its own, so only the caller's normal
        transient-error retry (``_run_with_retry``) can run it again.
        """
        statements = [
            statement
            for statement in (
                self.iterative_scan_statement(),
                self.ef_search_statement(top_k),
            )
            if statement is not None
        ]
        if statements:
            applied = False
            try:
                async with connection.transaction():
                    # No arguments: the simple protocol runs both statements.
                    await connection.execute("; ".join(statements))
                    applied = True
                    return await connection.fetch(sql, *params)
            except Exception as exc:  # noqa: BLE001 - see docstring
                if applied:
                    raise
                if not getattr(self, "_iterative_scan_warned", False):
                    self._iterative_scan_warned = True
                    logger.warning(
                        f"PostgreSQL, vector scan settings not applied ({exc}); "
                        "vector search may return fewer rows than exist"
                    )
        return await connection.fetch(sql, *params)

    async def configure_vchordrq(self, connection: asyncpg.Connection) -> None:
        """Configure VCHORDRQ extension for vector similarity search.

        Raises:
            asyncpg.exceptions.UndefinedObjectError: If VCHORDRQ extension is not installed
            asyncpg.exceptions.InvalidParameterValueError: If parameter value is invalid

        Note:
            This method does not catch exceptions. Configuration errors will fail-fast,
            while transient connection errors will be retried by _run_with_retry.
        """
        # Handle probes parameter - only set if non-empty value is provided
        if self.vchordrq_probes and str(self.vchordrq_probes).strip():
            await connection.execute(f"SET vchordrq.probes TO '{self.vchordrq_probes}'")
            logger.debug(f"PostgreSQL, VCHORDRQ probes set to: {self.vchordrq_probes}")

        # Handle epsilon parameter independently - check for None to allow 0.0 as valid value
        if self.vchordrq_epsilon is not None:
            await connection.execute(f"SET vchordrq.epsilon TO {self.vchordrq_epsilon}")
            logger.debug(
                f"PostgreSQL, VCHORDRQ epsilon set to: {self.vchordrq_epsilon}"
            )

    async def _migrate_llm_cache_schema(self):
        """Migrate LLM cache schema: add new columns and remove deprecated mode field"""
        try:
            # Check if all columns exist
            check_columns_sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'lightrag_llm_cache'
            AND column_name IN ('chunk_id', 'cache_type', 'queryparam', 'mode')
            """

            existing_columns = await self.query(check_columns_sql, multirows=True)
            existing_column_names = (
                {col["column_name"] for col in existing_columns}
                if existing_columns
                else set()
            )

            # Add missing chunk_id column
            if "chunk_id" not in existing_column_names:
                logger.info("Adding chunk_id column to LIGHTRAG_LLM_CACHE table")
                add_chunk_id_sql = """
                ALTER TABLE LIGHTRAG_LLM_CACHE
                ADD COLUMN chunk_id VARCHAR(255) NULL
                """
                await self.execute(add_chunk_id_sql)
                logger.info(
                    "Successfully added chunk_id column to LIGHTRAG_LLM_CACHE table"
                )
            else:
                logger.info(
                    "chunk_id column already exists in LIGHTRAG_LLM_CACHE table"
                )

            # Add missing cache_type column
            if "cache_type" not in existing_column_names:
                logger.info("Adding cache_type column to LIGHTRAG_LLM_CACHE table")
                add_cache_type_sql = """
                ALTER TABLE LIGHTRAG_LLM_CACHE
                ADD COLUMN cache_type VARCHAR(32) NULL
                """
                await self.execute(add_cache_type_sql)
                logger.info(
                    "Successfully added cache_type column to LIGHTRAG_LLM_CACHE table"
                )

                # Migrate existing data using optimized regex pattern
                logger.info(
                    "Migrating existing LLM cache data to populate cache_type field (optimized)"
                )
                optimized_update_sql = """
                UPDATE LIGHTRAG_LLM_CACHE
                SET cache_type = CASE
                    WHEN id ~ '^[^:]+:[^:]+:' THEN split_part(id, ':', 2)
                    ELSE 'extract'
                END
                WHERE cache_type IS NULL
                """
                await self.execute(optimized_update_sql)
                logger.info("Successfully migrated existing LLM cache data")
            else:
                logger.info(
                    "cache_type column already exists in LIGHTRAG_LLM_CACHE table"
                )

            # Add missing queryparam column
            if "queryparam" not in existing_column_names:
                logger.info("Adding queryparam column to LIGHTRAG_LLM_CACHE table")
                add_queryparam_sql = """
                ALTER TABLE LIGHTRAG_LLM_CACHE
                ADD COLUMN queryparam JSONB NULL
                """
                await self.execute(add_queryparam_sql)
                logger.info(
                    "Successfully added queryparam column to LIGHTRAG_LLM_CACHE table"
                )
            else:
                logger.info(
                    "queryparam column already exists in LIGHTRAG_LLM_CACHE table"
                )

            # Remove deprecated mode field if it exists
            if "mode" in existing_column_names:
                logger.info(
                    "Removing deprecated mode column from LIGHTRAG_LLM_CACHE table"
                )

                # First, drop the primary key constraint that includes mode
                drop_pk_sql = """
                ALTER TABLE LIGHTRAG_LLM_CACHE
                DROP CONSTRAINT IF EXISTS LIGHTRAG_LLM_CACHE_PK
                """
                await self.execute(drop_pk_sql)
                logger.info("Dropped old primary key constraint")

                # Drop the mode column
                drop_mode_sql = """
                ALTER TABLE LIGHTRAG_LLM_CACHE
                DROP COLUMN mode
                """
                await self.execute(drop_mode_sql)
                logger.info(
                    "Successfully removed mode column from LIGHTRAG_LLM_CACHE table"
                )

                # Create new primary key constraint without mode
                add_pk_sql = """
                ALTER TABLE LIGHTRAG_LLM_CACHE
                ADD CONSTRAINT LIGHTRAG_LLM_CACHE_PK PRIMARY KEY (workspace, id)
                """
                await self.execute(add_pk_sql)
                logger.info("Created new primary key constraint (workspace, id)")
            else:
                logger.info("mode column does not exist in LIGHTRAG_LLM_CACHE table")

        except Exception as e:
            logger.warning(f"Failed to migrate LLM cache schema: {e}")

    async def _migrate_timestamp_columns(self):
        """Migrate timestamp columns in tables to witimezone-free types, assuming original data is in UTC time"""
        # Tables and columns that need migration
        tables_to_migrate = {
            "LIGHTRAG_VDB_ENTITY": ["create_time", "update_time"],
            "LIGHTRAG_VDB_RELATION": ["create_time", "update_time"],
            "LIGHTRAG_DOC_CHUNKS": ["create_time", "update_time"],
            "LIGHTRAG_DOC_STATUS": ["created_at", "updated_at"],
        }

        try:
            # Filter out tables that don't exist (e.g., legacy vector tables may not exist)
            existing_tables = {}
            for table_name, columns in tables_to_migrate.items():
                if await self.check_table_exists(table_name):
                    existing_tables[table_name] = columns
                else:
                    logger.debug(
                        f"Table {table_name} does not exist, skipping timestamp migration"
                    )

            # Skip if no tables to migrate
            if not existing_tables:
                logger.debug("No tables found for timestamp migration")
                return

            # Use filtered tables for migration
            tables_to_migrate = existing_tables

            # Optimization: Batch check all columns in one query instead of 8 separate queries
            table_names_lower = [t.lower() for t in tables_to_migrate.keys()]
            all_column_names = list(
                set(col for cols in tables_to_migrate.values() for col in cols)
            )

            check_all_columns_sql = """
            SELECT table_name, column_name, data_type
            FROM information_schema.columns
            WHERE table_name = ANY($1)
            AND column_name = ANY($2)
            """

            all_columns_result = await self.query(
                check_all_columns_sql,
                [table_names_lower, all_column_names],
                multirows=True,
            )

            # Build lookup dict: (table_name, column_name) -> data_type
            column_types = {}
            if all_columns_result:
                column_types = {
                    (row["table_name"].upper(), row["column_name"]): row["data_type"]
                    for row in all_columns_result
                }

            # Now iterate and migrate only what's needed
            for table_name, columns in tables_to_migrate.items():
                for column_name in columns:
                    try:
                        data_type = column_types.get((table_name, column_name))

                        if not data_type:
                            logger.warning(
                                f"Column {table_name}.{column_name} does not exist, skipping migration"
                            )
                            continue

                        # Check column type
                        if data_type == "timestamp without time zone":
                            logger.debug(
                                f"Column {table_name}.{column_name} is already witimezone-free, no migration needed"
                            )
                            continue

                        # Execute migration, explicitly specifying UTC timezone for interpreting original data
                        logger.info(
                            f"Migrating {table_name}.{column_name} from {data_type} to TIMESTAMP(0) type"
                        )
                        migration_sql = f"""
                        ALTER TABLE {table_name}
                        ALTER COLUMN {column_name} TYPE TIMESTAMP(0),
                        ALTER COLUMN {column_name} SET DEFAULT CURRENT_TIMESTAMP
                        """

                        await self.execute(migration_sql)
                        logger.info(
                            f"Successfully migrated {table_name}.{column_name} to timezone-free type"
                        )
                    except Exception as e:
                        # Log error but don't interrupt the process
                        logger.warning(
                            f"Failed to migrate {table_name}.{column_name}: {e}"
                        )
        except Exception as e:
            logger.error(f"Failed to batch check timestamp columns: {e}")

    async def _migrate_doc_chunks_to_vdb_chunks(self):
        """
        Migrate data from LIGHTRAG_DOC_CHUNKS to LIGHTRAG_VDB_CHUNKS if specific conditions are met.
        This migration is intended for users who are upgrading and have an older table structure
        where LIGHTRAG_DOC_CHUNKS contained a `content_vector` column.

        """
        try:
            # 0. Check if both tables exist before proceeding
            vdb_chunks_exists = await self.check_table_exists("LIGHTRAG_VDB_CHUNKS")
            doc_chunks_exists = await self.check_table_exists("LIGHTRAG_DOC_CHUNKS")

            if not vdb_chunks_exists:
                logger.debug(
                    "Skipping migration: LIGHTRAG_VDB_CHUNKS table does not exist"
                )
                return

            if not doc_chunks_exists:
                logger.debug(
                    "Skipping migration: LIGHTRAG_DOC_CHUNKS table does not exist"
                )
                return

            # 1. Check if the new table LIGHTRAG_VDB_CHUNKS is empty
            vdb_chunks_count_sql = "SELECT COUNT(1) as count FROM LIGHTRAG_VDB_CHUNKS"
            vdb_chunks_count_result = await self.query(vdb_chunks_count_sql)
            if vdb_chunks_count_result and vdb_chunks_count_result["count"] > 0:
                logger.info(
                    "Skipping migration: LIGHTRAG_VDB_CHUNKS already contains data."
                )
                return

            # 2. Check if `content_vector` column exists in the old table
            check_column_sql = """
            SELECT 1 FROM information_schema.columns
            WHERE table_name = 'lightrag_doc_chunks' AND column_name = 'content_vector'
            """
            column_exists = await self.query(check_column_sql)
            if not column_exists:
                logger.info(
                    "Skipping migration: `content_vector` not found in LIGHTRAG_DOC_CHUNKS"
                )
                return

            # 3. Check if the old table LIGHTRAG_DOC_CHUNKS has data
            doc_chunks_count_sql = "SELECT COUNT(1) as count FROM LIGHTRAG_DOC_CHUNKS"
            doc_chunks_count_result = await self.query(doc_chunks_count_sql)
            if not doc_chunks_count_result or doc_chunks_count_result["count"] == 0:
                logger.info("Skipping migration: LIGHTRAG_DOC_CHUNKS is empty.")
                return

            # 4. Perform the migration
            logger.info(
                "Starting data migration from LIGHTRAG_DOC_CHUNKS to LIGHTRAG_VDB_CHUNKS..."
            )
            migration_sql = """
            INSERT INTO LIGHTRAG_VDB_CHUNKS (
                id, workspace, full_doc_id, chunk_order_index, tokens, content,
                content_vector, file_path, create_time, update_time
            )
            SELECT
                id, workspace, full_doc_id, chunk_order_index, tokens, content,
                content_vector, file_path, create_time, update_time
            FROM LIGHTRAG_DOC_CHUNKS
            ON CONFLICT (workspace, id) DO NOTHING;
            """
            await self.execute(migration_sql)
            logger.info("Data migration to LIGHTRAG_VDB_CHUNKS completed successfully.")

        except Exception as e:
            logger.error(f"Failed during data migration to LIGHTRAG_VDB_CHUNKS: {e}")
            # Do not re-raise, to allow the application to start

    async def _check_llm_cache_needs_migration(self):
        """Check if LLM cache data needs migration by examining any record with old format"""
        try:
            # Optimized query: directly check for old format records without sorting
            check_sql = """
            SELECT 1 FROM LIGHTRAG_LLM_CACHE
            WHERE id NOT LIKE '%:%'
            LIMIT 1
            """
            result = await self.query(check_sql)

            # If any old format record exists, migration is needed
            return result is not None

        except Exception as e:
            logger.warning(f"Failed to check LLM cache migration status: {e}")
            return False

    async def _migrate_llm_cache_to_flattened_keys(self):
        """Optimized version: directly execute single UPDATE migration to migrate old format cache keys to flattened format"""
        try:
            # Check if migration is needed
            check_sql = """
            SELECT COUNT(*) as count FROM LIGHTRAG_LLM_CACHE
            WHERE id NOT LIKE '%:%'
            """
            result = await self.query(check_sql)

            if not result or result["count"] == 0:
                logger.info("No old format LLM cache data found, skipping migration")
                return

            old_count = result["count"]
            logger.info(f"Found {old_count} old format cache records")

            # Check potential primary key conflicts (optional but recommended)
            conflict_check_sql = """
            WITH new_ids AS (
                SELECT
                    workspace,
                    mode,
                    id as old_id,
                    mode || ':' ||
                    CASE WHEN mode = 'default' THEN 'extract' ELSE 'unknown' END || ':' ||
                    md5(original_prompt) as new_id
                FROM LIGHTRAG_LLM_CACHE
                WHERE id NOT LIKE '%:%'
            )
            SELECT COUNT(*) as conflicts
            FROM new_ids n1
            JOIN LIGHTRAG_LLM_CACHE existing
            ON existing.workspace = n1.workspace
            AND existing.mode = n1.mode
            AND existing.id = n1.new_id
            WHERE existing.id LIKE '%:%'  -- Only check conflicts with existing new format records
            """

            conflict_result = await self.query(conflict_check_sql)
            if conflict_result and conflict_result["conflicts"] > 0:
                logger.warning(
                    f"Found {conflict_result['conflicts']} potential ID conflicts with existing records"
                )
                # Can choose to continue or abort, here we choose to continue and log warning

            # Execute single UPDATE migration
            logger.info("Starting optimized LLM cache migration...")
            migration_sql = """
            UPDATE LIGHTRAG_LLM_CACHE
            SET
                id = mode || ':' ||
                     CASE WHEN mode = 'default' THEN 'extract' ELSE 'unknown' END || ':' ||
                     md5(original_prompt),
                cache_type = CASE WHEN mode = 'default' THEN 'extract' ELSE 'unknown' END,
                update_time = CURRENT_TIMESTAMP
            WHERE id NOT LIKE '%:%'
            """

            # Execute migration
            await self.execute(migration_sql)

            # Verify migration results
            verify_sql = """
            SELECT COUNT(*) as remaining_old FROM LIGHTRAG_LLM_CACHE
            WHERE id NOT LIKE '%:%'
            """
            verify_result = await self.query(verify_sql)
            remaining = verify_result["remaining_old"] if verify_result else -1

            if remaining == 0:
                logger.info(
                    f"✅ Successfully migrated {old_count} LLM cache records to flattened format"
                )
            else:
                logger.warning(
                    f"⚠️ Migration completed but {remaining} old format records remain"
                )

        except Exception as e:
            logger.error(f"Optimized LLM cache migration failed: {e}")
            raise

    async def _migrate_doc_status_add_chunks_list(self):
        """Add chunks_list column to LIGHTRAG_DOC_STATUS table if it doesn't exist"""
        try:
            # Check if chunks_list column exists
            check_column_sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'lightrag_doc_status'
            AND column_name = 'chunks_list'
            """

            column_info = await self.query(check_column_sql)
            if not column_info:
                logger.info("Adding chunks_list column to LIGHTRAG_DOC_STATUS table")
                add_column_sql = """
                ALTER TABLE LIGHTRAG_DOC_STATUS
                ADD COLUMN chunks_list JSONB NULL DEFAULT '[]'::jsonb
                """
                await self.execute(add_column_sql)
                logger.info(
                    "Successfully added chunks_list column to LIGHTRAG_DOC_STATUS table"
                )
            else:
                logger.info(
                    "chunks_list column already exists in LIGHTRAG_DOC_STATUS table"
                )
        except Exception as e:
            logger.warning(
                f"Failed to add chunks_list column to LIGHTRAG_DOC_STATUS: {e}"
            )

    async def _migrate_text_chunks_add_llm_cache_list(self):
        """Add llm_cache_list column to LIGHTRAG_DOC_CHUNKS table if it doesn't exist"""
        try:
            # Check if llm_cache_list column exists
            check_column_sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'lightrag_doc_chunks'
            AND column_name = 'llm_cache_list'
            """

            column_info = await self.query(check_column_sql)
            if not column_info:
                logger.info("Adding llm_cache_list column to LIGHTRAG_DOC_CHUNKS table")
                add_column_sql = """
                ALTER TABLE LIGHTRAG_DOC_CHUNKS
                ADD COLUMN llm_cache_list JSONB NULL DEFAULT '[]'::jsonb
                """
                await self.execute(add_column_sql)
                logger.info(
                    "Successfully added llm_cache_list column to LIGHTRAG_DOC_CHUNKS table"
                )
            else:
                logger.info(
                    "llm_cache_list column already exists in LIGHTRAG_DOC_CHUNKS table"
                )
        except Exception as e:
            logger.warning(
                f"Failed to add llm_cache_list column to LIGHTRAG_DOC_CHUNKS: {e}"
            )

    async def _migrate_doc_status_add_track_id(self):
        """Add track_id column to LIGHTRAG_DOC_STATUS table if it doesn't exist and create index"""
        try:
            # Check if track_id column exists
            check_column_sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'lightrag_doc_status'
            AND column_name = 'track_id'
            """

            column_info = await self.query(check_column_sql)
            if not column_info:
                logger.info("Adding track_id column to LIGHTRAG_DOC_STATUS table")
                add_column_sql = """
                ALTER TABLE LIGHTRAG_DOC_STATUS
                ADD COLUMN track_id VARCHAR(255) NULL
                """
                await self.execute(add_column_sql)
                logger.info(
                    "Successfully added track_id column to LIGHTRAG_DOC_STATUS table"
                )
            else:
                logger.info(
                    "track_id column already exists in LIGHTRAG_DOC_STATUS table"
                )

            # Check if track_id index exists
            check_index_sql = """
            SELECT indexname
            FROM pg_indexes
            WHERE tablename = 'lightrag_doc_status'
            AND indexname = 'idx_lightrag_doc_status_track_id'
            """

            index_info = await self.query(check_index_sql)
            if not index_info:
                logger.info(
                    "Creating index on track_id column for LIGHTRAG_DOC_STATUS table"
                )
                create_index_sql = """
                CREATE INDEX idx_lightrag_doc_status_track_id ON LIGHTRAG_DOC_STATUS (track_id)
                """
                await self.execute(create_index_sql)
                logger.info(
                    "Successfully created index on track_id column for LIGHTRAG_DOC_STATUS table"
                )
            else:
                logger.info(
                    "Index on track_id column already exists for LIGHTRAG_DOC_STATUS table"
                )

        except Exception as e:
            logger.warning(
                f"Failed to add track_id column or index to LIGHTRAG_DOC_STATUS: {e}"
            )

    async def _migrate_doc_status_add_metadata_error_msg(self):
        """Add metadata and error_msg columns to LIGHTRAG_DOC_STATUS table if they don't exist"""
        try:
            # Check if metadata column exists
            check_metadata_sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'lightrag_doc_status'
            AND column_name = 'metadata'
            """

            metadata_info = await self.query(check_metadata_sql)
            if not metadata_info:
                logger.info("Adding metadata column to LIGHTRAG_DOC_STATUS table")
                add_metadata_sql = """
                ALTER TABLE LIGHTRAG_DOC_STATUS
                ADD COLUMN metadata JSONB NULL DEFAULT '{}'::jsonb
                """
                await self.execute(add_metadata_sql)
                logger.info(
                    "Successfully added metadata column to LIGHTRAG_DOC_STATUS table"
                )
            else:
                logger.info(
                    "metadata column already exists in LIGHTRAG_DOC_STATUS table"
                )

            # Check if error_msg column exists
            check_error_msg_sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'lightrag_doc_status'
            AND column_name = 'error_msg'
            """

            error_msg_info = await self.query(check_error_msg_sql)
            if not error_msg_info:
                logger.info("Adding error_msg column to LIGHTRAG_DOC_STATUS table")
                add_error_msg_sql = """
                ALTER TABLE LIGHTRAG_DOC_STATUS
                ADD COLUMN error_msg TEXT NULL
                """
                await self.execute(add_error_msg_sql)
                logger.info(
                    "Successfully added error_msg column to LIGHTRAG_DOC_STATUS table"
                )
            else:
                logger.info(
                    "error_msg column already exists in LIGHTRAG_DOC_STATUS table"
                )

        except Exception as e:
            logger.warning(
                f"Failed to add metadata/error_msg columns to LIGHTRAG_DOC_STATUS: {e}"
            )

    async def _migrate_doc_full_add_pipeline_fields(self):
        """Add pipeline-derived fields to LIGHTRAG_DOC_FULL if they don't exist.

        Each ALTER is guarded individually so a single failure does not abort
        the remaining columns; the migration is idempotent and retried on
        every startup until all columns are present.
        """
        # content_hash uses TEXT (not VARCHAR(N)) so the column stays
        # algorithm-agnostic; future SHA-512 / base64 hashes do not require a
        # schema change. process_options is an opaque selector string emitted
        # by sanitize_process_options() (e.g. "Fi"). parse_engine is TEXT (not
        # VARCHAR(32)) because it may carry an encoded engine-parameter
        # directive, e.g. "mineru(page_range=1-3,language=en)", which exceeds 32
        # chars; existing VARCHAR(32) columns are widened below.
        columns_to_add = [
            ("sidecar_location", "TEXT NULL"),
            ("parse_format", "VARCHAR(32) NULL DEFAULT 'raw'"),
            ("content_hash", "TEXT NULL"),
            ("process_options", "TEXT NULL"),
            ("chunk_options", "JSONB NULL DEFAULT '{}'::jsonb"),
            ("parse_engine", "TEXT NULL"),
        ]
        try:
            existing = await self.query(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'lightrag_doc_full'
                  AND column_name = ANY($1)
                """,
                [[c for c, _ in columns_to_add]],
                multirows=True,
            )
            existing_names = {row["column_name"] for row in (existing or [])}
        except Exception as e:
            logger.warning(
                f"Failed to inspect LIGHTRAG_DOC_FULL columns for migration: {e}"
            )
            existing_names = set()

        for col_name, col_type in columns_to_add:
            if col_name in existing_names:
                logger.debug(f"Column {col_name} already exists in LIGHTRAG_DOC_FULL")
                continue
            try:
                alter_sql = (
                    f"ALTER TABLE LIGHTRAG_DOC_FULL ADD COLUMN {col_name} {col_type}"
                )
                logger.info(f"Adding {col_name} column to LIGHTRAG_DOC_FULL table")
                await self.execute(alter_sql)
                logger.info(
                    f"Successfully added {col_name} column to LIGHTRAG_DOC_FULL table"
                )
            except Exception as e:
                logger.error(
                    f"Failed to add column {col_name} to LIGHTRAG_DOC_FULL: {e}"
                )

        # Widen a pre-existing parse_engine column from the original
        # VARCHAR(32) to TEXT so an encoded engine-parameter directive (e.g.
        # "mineru(page_range=1-3,language=en)") is not truncated / rejected as
        # too long. Idempotent: skipped when already TEXT.
        try:
            col = await self.query(
                """
                SELECT data_type
                FROM information_schema.columns
                WHERE table_name = 'lightrag_doc_full'
                  AND column_name = 'parse_engine'
                """,
            )
            cur_type = col.get("data_type") if col else None
            if cur_type and cur_type != "text":
                logger.info(
                    f"Widening LIGHTRAG_DOC_FULL.parse_engine to TEXT (was {cur_type})"
                )
                await self.execute(
                    "ALTER TABLE LIGHTRAG_DOC_FULL ALTER COLUMN parse_engine TYPE TEXT"
                )
        except Exception as e:
            logger.error(f"Failed to widen LIGHTRAG_DOC_FULL.parse_engine to TEXT: {e}")

    async def _migrate_doc_status_add_content_hash(self):
        """Add content_hash column to LIGHTRAG_DOC_STATUS table if it doesn't exist."""
        try:
            check_column_sql = """
            SELECT column_name
            FROM information_schema.columns
            WHERE table_name = 'lightrag_doc_status'
              AND column_name = 'content_hash'
            """
            column_info = await self.query(check_column_sql)
            if not column_info:
                logger.info("Adding content_hash column to LIGHTRAG_DOC_STATUS table")
                # TEXT (not VARCHAR(N)) so the column is agnostic to the hash
                # algorithm; today the pipeline writes 64-char SHA-256 hex.
                await self.execute(
                    "ALTER TABLE LIGHTRAG_DOC_STATUS ADD COLUMN content_hash TEXT NULL"
                )
                logger.info(
                    "Successfully added content_hash column to LIGHTRAG_DOC_STATUS table"
                )
            else:
                logger.debug(
                    "content_hash column already exists in LIGHTRAG_DOC_STATUS table"
                )
        except Exception as e:
            logger.error(
                f"Failed to add content_hash column to LIGHTRAG_DOC_STATUS: {e}"
            )

        try:
            check_index_sql = """
            SELECT indexname FROM pg_indexes
            WHERE tablename = 'lightrag_doc_status'
              AND indexname = 'idx_lightrag_doc_status_workspace_content_hash'
            """
            index_info = await self.query(check_index_sql)
            if not index_info:
                logger.info(
                    "Creating partial index idx_lightrag_doc_status_workspace_content_hash"
                )
                await self.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_lightrag_doc_status_workspace_content_hash
                    ON LIGHTRAG_DOC_STATUS (workspace, content_hash)
                    WHERE content_hash IS NOT NULL AND content_hash <> ''
                    """
                )
        except Exception as e:
            logger.error(
                f"Failed to create partial content_hash index on LIGHTRAG_DOC_STATUS: {e}"
            )

    async def _migrate_doc_status_add_scheduling_index(self):
        """Create the keyset-sweep index backing the memory-bounding scheduling
        page API (Phase 1).

        ``NULLS FIRST`` is load-bearing, not decoration. PostgreSQL's default for
        ``ASC`` is NULLS LAST, so an index declared ``(… created_at, id)`` does
        NOT satisfy ``ORDER BY created_at ASC NULLS FIRST, id ASC`` — the planner
        cannot use it for ordering and falls back to a bitmap scan plus a
        top-N sort of every row past the cursor. Measured at 60k rows: the old
        index sorted 7583 rows per page; with this one the same page is an
        ordered index scan touching exactly ``limit`` rows (500), 4.6ms → 0.23ms.

        Superseded name: the old index is dropped, because
        ``CREATE INDEX IF NOT EXISTS`` on the same name would keep the (wrong)
        existing definition forever. A doc_status index is derived state, so
        rebuilding it is inside the documented upgrade envelope.

        Order matters: create, VERIFY from ``pg_indexes``, and only then retire
        the superseded index. Dropping first and swallowing a failed create left
        the table with NO scheduling index — strictly worse than before the
        upgrade, and silently: the service starts, pages stay correct and
        memory-bounded (the top-N sort keeps only ``limit`` rows), and only the
        I/O degrades to a full scan plus a sort per page. Verification reads the
        catalog rather than inferring success from the absence of an exception.

        A missing index is NOT fatal — index DDL can fail transiently (lock
        timeout, concurrent DDL, a role without CREATE) and every startup retries
        — but it is reported at WARNING with the consequence and the DDL to run
        by hand, because nothing else about a degraded plan is observable.

        Guarded and idempotent — retried on every startup until present.
        """
        index_name = "idx_lightrag_doc_status_ws_status_created_nf_id"
        create_sql = (
            f"CREATE INDEX IF NOT EXISTS {index_name} "
            "ON LIGHTRAG_DOC_STATUS "
            "(workspace, status, created_at NULLS FIRST, id)"
        )
        superseded_name = "idx_lightrag_doc_status_ws_status_created_id"

        try:
            if not await self._doc_status_index_exists(index_name):
                logger.info(f"Creating index {index_name} on LIGHTRAG_DOC_STATUS")
                await self.execute(create_sql)
        except Exception as e:
            logger.error(
                f"Failed to create index {index_name} on LIGHTRAG_DOC_STATUS: {e}"
            )

        try:
            created = await self._doc_status_index_exists(index_name)
        except Exception as verify_error:
            logger.error(
                f"Could not verify scheduling index {index_name}: {verify_error}"
            )
            created = False

        if not created:
            logger.warning(
                f"Scheduling index {index_name} is MISSING on LIGHTRAG_DOC_STATUS: "
                "every scheduling page falls back to a full scan plus a per-page "
                "sort (O(rows) I/O per page, O(rows²/page_size) per sweep). "
                f"Keeping the superseded index {superseded_name} so paging is no "
                "worse than before this upgrade; startup retries the creation. "
                f"To create it by hand: {create_sql}"
            )
            return

        # Only now is the old index dead weight: it costs writes without ever
        # serving the page query (PG's ASC default is NULLS LAST).
        try:
            await self.execute(f"DROP INDEX IF EXISTS {superseded_name}")
        except Exception as drop_error:  # pragma: no cover - best effort
            logger.warning(f"Could not drop superseded scheduling index: {drop_error}")

    async def _doc_status_index_exists(self, index_name: str) -> bool:
        """Is ``index_name`` present on LIGHTRAG_DOC_STATUS, per the catalog?"""
        rows = await self.query(
            """
            SELECT indexname FROM pg_indexes
            WHERE tablename = 'lightrag_doc_status'
              AND indexname = $1
            """,
            [index_name],
        )
        return bool(rows)

    async def _migrate_text_chunks_add_heading_sidecar(self):
        """Add heading and sidecar JSONB columns to LIGHTRAG_DOC_CHUNKS if missing."""
        columns_to_add = [
            ("heading", "JSONB NULL DEFAULT '{}'::jsonb"),
            ("sidecar", "JSONB NULL DEFAULT '{}'::jsonb"),
        ]
        try:
            existing = await self.query(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_name = 'lightrag_doc_chunks'
                  AND column_name = ANY($1)
                """,
                [[c for c, _ in columns_to_add]],
                multirows=True,
            )
            existing_names = {row["column_name"] for row in (existing or [])}
        except Exception as e:
            logger.warning(
                f"Failed to inspect LIGHTRAG_DOC_CHUNKS columns for migration: {e}"
            )
            existing_names = set()

        for col_name, col_type in columns_to_add:
            if col_name in existing_names:
                logger.debug(f"Column {col_name} already exists in LIGHTRAG_DOC_CHUNKS")
                continue
            try:
                alter_sql = (
                    f"ALTER TABLE LIGHTRAG_DOC_CHUNKS ADD COLUMN {col_name} {col_type}"
                )
                logger.info(f"Adding {col_name} column to LIGHTRAG_DOC_CHUNKS table")
                await self.execute(alter_sql)
                logger.info(
                    f"Successfully added {col_name} column to LIGHTRAG_DOC_CHUNKS table"
                )
            except Exception as e:
                logger.error(
                    f"Failed to add column {col_name} to LIGHTRAG_DOC_CHUNKS: {e}"
                )

    async def _migrate_field_lengths(self):
        """Migrate database field lengths: entity_name, source_id, target_id, file_path and the relation tracking id"""
        # Define the field changes needed
        field_migrations = [
            {
                "table": "LIGHTRAG_VDB_ENTITY",
                "column": "entity_name",
                "old_type": "character varying(255)",
                "new_type": "VARCHAR(512)",
                "description": "entity_name from 255 to 512",
            },
            {
                "table": "LIGHTRAG_VDB_RELATION",
                "column": "source_id",
                "old_type": "character varying(256)",
                "new_type": "VARCHAR(512)",
                "description": "source_id from 256 to 512",
            },
            {
                "table": "LIGHTRAG_VDB_RELATION",
                "column": "target_id",
                "old_type": "character varying(256)",
                "new_type": "VARCHAR(512)",
                "description": "target_id from 256 to 512",
            },
            {
                "table": "LIGHTRAG_DOC_CHUNKS",
                "column": "file_path",
                "old_type": "character varying(256)",
                "new_type": "TEXT",
                "description": "file_path to TEXT NULL",
            },
            {
                "table": "LIGHTRAG_VDB_CHUNKS",
                "column": "file_path",
                "old_type": "character varying(256)",
                "new_type": "TEXT",
                "description": "file_path to TEXT NULL",
            },
            {
                # A relation tracking key is "<src><SEP><tgt>": two entity names
                # of up to DEFAULT_ENTITY_NAME_MAX_LENGTH characters each, so
                # up to 517 characters -- more than the original VARCHAR(512).
                "table": "LIGHTRAG_RELATION_CHUNKS",
                "column": "id",
                "old_type": "character varying(512)",
                "new_type": "VARCHAR(1024)",
                "description": "id from 512 to 1024",
            },
        ]

        try:
            # Filter out tables that don't exist (e.g., legacy vector tables may not exist)
            existing_migrations = []
            for migration in field_migrations:
                if await self.check_table_exists(migration["table"]):
                    existing_migrations.append(migration)
                else:
                    logger.debug(
                        f"Table {migration['table']} does not exist, skipping field length migration for {migration['column']}"
                    )

            # Skip if no migrations to process
            if not existing_migrations:
                logger.debug("No tables found for field length migration")
                return

            # Use filtered migrations for processing
            field_migrations = existing_migrations

            # Optimization: Batch check all columns in one query instead of 5 separate queries
            unique_tables = list(set(m["table"].lower() for m in field_migrations))
            unique_columns = list(set(m["column"] for m in field_migrations))

            check_all_columns_sql = """
            SELECT table_name, column_name, data_type, character_maximum_length, is_nullable
            FROM information_schema.columns
            WHERE table_name = ANY($1)
            AND column_name = ANY($2)
            """

            all_columns_result = await self.query(
                check_all_columns_sql, [unique_tables, unique_columns], multirows=True
            )

            # Build lookup dict: (table_name, column_name) -> column_info
            column_info_map = {}
            if all_columns_result:
                column_info_map = {
                    (row["table_name"].upper(), row["column_name"]): row
                    for row in all_columns_result
                }

            # Now iterate and migrate only what's needed
            for migration in field_migrations:
                try:
                    column_info = column_info_map.get(
                        (migration["table"], migration["column"])
                    )

                    if not column_info:
                        logger.warning(
                            f"Column {migration['table']}.{migration['column']} does not exist, skipping migration"
                        )
                        continue

                    current_type = column_info.get("data_type", "").lower()
                    current_length = column_info.get("character_maximum_length")

                    # Check if migration is needed
                    needs_migration = False

                    if migration["column"] == "entity_name" and current_length == 255:
                        needs_migration = True
                    elif (
                        migration["column"] in ["source_id", "target_id"]
                        and current_length == 256
                    ):
                        needs_migration = True
                    elif (
                        migration["column"] == "file_path"
                        and current_type == "character varying"
                    ):
                        needs_migration = True
                    elif (
                        migration["column"] == "id"
                        and current_length is not None
                        and current_length < 1024
                    ):
                        needs_migration = True

                    if needs_migration:
                        logger.info(
                            f"Migrating {migration['table']}.{migration['column']}: {migration['description']}"
                        )

                        # Execute the migration
                        alter_sql = f"""
                        ALTER TABLE {migration["table"]}
                        ALTER COLUMN {migration["column"]} TYPE {migration["new_type"]}
                        """

                        await self.execute(alter_sql)
                        logger.info(
                            f"Successfully migrated {migration['table']}.{migration['column']}"
                        )
                    else:
                        logger.debug(
                            f"Column {migration['table']}.{migration['column']} already has correct type, no migration needed"
                        )

                except Exception as e:
                    # Log error but don't interrupt the process
                    logger.warning(
                        f"Failed to migrate {migration['table']}.{migration['column']}: {e}"
                    )
        except Exception as e:
            logger.error(f"Failed to batch check field lengths: {e}")

    async def check_tables(self):
        if getattr(self, "auto_migrate", True) is False:
            from .postgres_schema import COMMON_TABLES, validate_table

            for table, columns in COMMON_TABLES.items():
                await validate_table(self, table, columns)
            # A failed read must not become "no migration needed" here.
            legacy_cache = await self.query(
                "SELECT 1 FROM LIGHTRAG_LLM_CACHE WHERE id NOT LIKE '%:%' LIMIT 1"
            )
            if legacy_cache is not None:
                raise PostgresSchemaProvisioningError(
                    "POSTGRES_AUTO_MIGRATE=false: LIGHTRAG_LLM_CACHE needs flattened "
                    "cache keys. Have an administrator run initialization with "
                    "POSTGRES_AUTO_MIGRATE=true before starting runtime workers. "
                    "See docs/PostgreSQLNoDDL.md."
                )
            return
        # A column added to TABLES or by a migration below must also be added to
        # postgres_schema's catalogues, which No-DDL startup validates against.
        # Vector tables that should be skipped - they are created by PGVectorStorage.setup_table()
        # with proper embedding model and dimension suffix for data isolation
        vector_tables_to_skip = {
            "LIGHTRAG_VDB_CHUNKS",
            "LIGHTRAG_VDB_ENTITY",
            "LIGHTRAG_VDB_RELATION",
        }

        # First create all tables (except vector tables)
        for k, v in TABLES.items():
            # Skip vector tables - they are created by PGVectorStorage.setup_table()
            if k in vector_tables_to_skip:
                continue

            # Probe with to_regclass rather than selecting from the table: a
            # failed SELECT goes through query(), which logs an ERROR, so a
            # fresh database would report every missing table as an error
            # right before creating it.
            if not await self.check_table_exists(k):
                try:
                    logger.info(f"PostgreSQL, Try Creating table {k} in database")
                    # Another process may create it between the probe and here
                    # (two instances first-starting on one database);
                    # PostgreSQL then raises 23505 on pg_type, not 42P07.
                    # ignore_if_exists also swallows 3F000, which a search_path
                    # naming no existing schema raises, so the outcome is
                    # decided by probing again, not by the absence of an error.
                    # The index creation below is not fenced: a lost race there
                    # logs an error and goes on, the index being present.
                    await self.execute(v["ddl"], ignore_if_exists=True)
                    if not await self.check_table_exists(k):
                        raise PostgresSchemaProvisioningError(
                            f"PostgreSQL, table {k} does not exist after "
                            "CREATE TABLE; check that the connection's "
                            "search_path names an existing schema"
                        )
                    logger.info(f"PostgreSQL, table {k} is present in database")
                except Exception as e:
                    logger.error(
                        f"PostgreSQL, Failed to create table {k} in database, Please verify the connection with PostgreSQL database, Got: {e}"
                    )
                    raise e

        # Batch check all indexes at once (optimization: single query instead of N queries)
        try:
            # Exclude vector tables from index creation since they are created by PGVectorStorage.setup_table()
            table_names = [k for k in TABLES.keys() if k not in vector_tables_to_skip]
            table_names_lower = [t.lower() for t in table_names]

            # Get all existing indexes for our tables in one query
            check_all_indexes_sql = """
            SELECT indexname, tablename
            FROM pg_indexes
            WHERE tablename = ANY($1)
            """
            existing_indexes_result = await self.query(
                check_all_indexes_sql, [table_names_lower], multirows=True
            )

            # Build a set of existing index names for fast lookup
            existing_indexes = set()
            if existing_indexes_result:
                existing_indexes = {row["indexname"] for row in existing_indexes_result}

            # Create missing indexes
            for k in table_names:
                # Create index for id column if missing
                index_name = f"idx_{k.lower()}_id"
                if index_name not in existing_indexes:
                    try:
                        create_index_sql = f"CREATE INDEX {index_name} ON {k}(id)"
                        logger.info(
                            f"PostgreSQL, Creating index {index_name} on table {k}"
                        )
                        await self.execute(create_index_sql)
                    except Exception as e:
                        logger.error(
                            f"PostgreSQL, Failed to create index {index_name}, Got: {e}"
                        )

                # Create composite index for (workspace, id) if missing
                composite_index_name = f"idx_{k.lower()}_workspace_id"
                if composite_index_name not in existing_indexes:
                    try:
                        create_composite_index_sql = (
                            f"CREATE INDEX {composite_index_name} ON {k}(workspace, id)"
                        )
                        logger.info(
                            f"PostgreSQL, Creating composite index {composite_index_name} on table {k}"
                        )
                        await self.execute(create_composite_index_sql)
                    except Exception as e:
                        logger.error(
                            f"PostgreSQL, Failed to create composite index {composite_index_name}, Got: {e}"
                        )
        except Exception as e:
            logger.error(f"PostgreSQL, Failed to batch check/create indexes: {e}")

        # NOTE: Vector index creation moved to PGVectorStorage.setup_table()
        # Each vector storage instance creates its own index with correct embedding_dim

        # After all tables are created, attempt to migrate timestamp fields
        try:
            await self._migrate_timestamp_columns()
        except Exception as e:
            logger.error(f"PostgreSQL, Failed to migrate timestamp columns: {e}")
            # Don't throw an exception, allow the initialization process to continue

        # Migrate LLM cache schema: add new columns and remove deprecated mode field
        try:
            await self._migrate_llm_cache_schema()
        except Exception as e:
            logger.error(f"PostgreSQL, Failed to migrate LLM cache schema: {e}")
            # Don't throw an exception, allow the initialization process to continue

        # Finally, attempt to migrate old doc chunks data if needed
        try:
            await self._migrate_doc_chunks_to_vdb_chunks()
        except Exception as e:
            logger.error(f"PostgreSQL, Failed to migrate doc_chunks to vdb_chunks: {e}")

        # Check and migrate LLM cache to flattened keys if needed
        try:
            if await self._check_llm_cache_needs_migration():
                await self._migrate_llm_cache_to_flattened_keys()
        except Exception as e:
            logger.error(f"PostgreSQL, LLM cache migration failed: {e}")

        # Migrate doc status to add chunks_list field if needed
        try:
            await self._migrate_doc_status_add_chunks_list()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to migrate doc status chunks_list field: {e}"
            )

        # Migrate text chunks to add llm_cache_list field if needed
        try:
            await self._migrate_text_chunks_add_llm_cache_list()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to migrate text chunks llm_cache_list field: {e}"
            )

        # Migrate field lengths for entity_name, source_id, target_id, and file_path
        try:
            await self._migrate_field_lengths()
        except Exception as e:
            logger.error(f"PostgreSQL, Failed to migrate field lengths: {e}")

        # Migrate doc status to add track_id field if needed
        try:
            await self._migrate_doc_status_add_track_id()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to migrate doc status track_id field: {e}"
            )

        # Migrate doc status to add metadata and error_msg fields if needed
        try:
            await self._migrate_doc_status_add_metadata_error_msg()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to migrate doc status metadata/error_msg fields: {e}"
            )

        # Create pagination optimization indexes for LIGHTRAG_DOC_STATUS
        try:
            await self._create_pagination_indexes()
        except Exception as e:
            logger.error(f"PostgreSQL, Failed to create pagination indexes: {e}")

        # Migrate to ensure new tables LIGHTRAG_FULL_ENTITIES and LIGHTRAG_FULL_RELATIONS exist
        try:
            await self._migrate_create_full_entities_relations_tables()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to create full entities/relations tables: {e}"
            )

        # Migrate LIGHTRAG_DOC_FULL to add pipeline-derived fields used by the
        # JSON storage parity: sidecar_location / parse_format / content_hash /
        # process_options / chunk_options / parse_engine
        try:
            await self._migrate_doc_full_add_pipeline_fields()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to migrate LIGHTRAG_DOC_FULL pipeline fields: {e}"
            )

        # Migrate LIGHTRAG_DOC_STATUS to add content_hash column for content
        # dedup queries
        try:
            await self._migrate_doc_status_add_content_hash()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to migrate LIGHTRAG_DOC_STATUS content_hash field: {e}"
            )

        # Migrate LIGHTRAG_DOC_CHUNKS to add heading / sidecar JSONB columns
        try:
            await self._migrate_text_chunks_add_heading_sidecar()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to migrate LIGHTRAG_DOC_CHUNKS heading/sidecar fields: {e}"
            )

        # Migrate LIGHTRAG_DOC_STATUS to add the keyset-sweep index backing the
        # memory-bounding scheduling page API (Phase 1)
        try:
            await self._migrate_doc_status_add_scheduling_index()
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to migrate LIGHTRAG_DOC_STATUS scheduling index: {e}"
            )

    async def _migrate_create_full_entities_relations_tables(self):
        """Create LIGHTRAG_FULL_ENTITIES and LIGHTRAG_FULL_RELATIONS tables if they don't exist"""
        tables_to_check = [
            {
                "name": "LIGHTRAG_FULL_ENTITIES",
                "ddl": TABLES["LIGHTRAG_FULL_ENTITIES"]["ddl"],
                "description": "Full entities storage table",
            },
            {
                "name": "LIGHTRAG_FULL_RELATIONS",
                "ddl": TABLES["LIGHTRAG_FULL_RELATIONS"]["ddl"],
                "description": "Full relations storage table",
            },
        ]

        for table_info in tables_to_check:
            table_name = table_info["name"]
            try:
                table_exists = await self.check_table_exists(table_name)

                if not table_exists:
                    logger.info(f"Creating table {table_name}")
                    await self.execute(table_info["ddl"])
                    logger.info(
                        f"Successfully created {table_info['description']}: {table_name}"
                    )

                    # Create basic indexes for the new table
                    try:
                        # Create index for id column
                        index_name = f"idx_{table_name.lower()}_id"
                        create_index_sql = (
                            f"CREATE INDEX {index_name} ON {table_name}(id)"
                        )
                        await self.execute(create_index_sql)
                        logger.info(f"Created index {index_name} on table {table_name}")

                        # Create composite index for (workspace, id) columns
                        composite_index_name = f"idx_{table_name.lower()}_workspace_id"
                        create_composite_index_sql = f"CREATE INDEX {composite_index_name} ON {table_name}(workspace, id)"
                        await self.execute(create_composite_index_sql)
                        logger.info(
                            f"Created composite index {composite_index_name} on table {table_name}"
                        )

                    except Exception as e:
                        logger.warning(
                            f"Failed to create indexes for table {table_name}: {e}"
                        )

                else:
                    logger.debug(f"Table {table_name} already exists")

            except Exception as e:
                logger.error(f"Failed to create table {table_name}: {e}")

    async def _create_pagination_indexes(self):
        """Create indexes to optimize pagination queries for LIGHTRAG_DOC_STATUS"""
        indexes = [
            {
                "name": "idx_lightrag_doc_status_workspace_status_updated_at",
                "sql": "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_lightrag_doc_status_workspace_status_updated_at ON LIGHTRAG_DOC_STATUS (workspace, status, updated_at DESC)",
                "description": "Composite index for workspace + status + updated_at pagination",
            },
            {
                "name": "idx_lightrag_doc_status_workspace_status_created_at",
                "sql": "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_lightrag_doc_status_workspace_status_created_at ON LIGHTRAG_DOC_STATUS (workspace, status, created_at DESC)",
                "description": "Composite index for workspace + status + created_at pagination",
            },
            {
                "name": "idx_lightrag_doc_status_workspace_updated_at",
                "sql": "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_lightrag_doc_status_workspace_updated_at ON LIGHTRAG_DOC_STATUS (workspace, updated_at DESC)",
                "description": "Index for workspace + updated_at pagination (all statuses)",
            },
            {
                "name": "idx_lightrag_doc_status_workspace_created_at",
                "sql": "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_lightrag_doc_status_workspace_created_at ON LIGHTRAG_DOC_STATUS (workspace, created_at DESC)",
                "description": "Index for workspace + created_at pagination (all statuses)",
            },
            {
                "name": "idx_lightrag_doc_status_workspace_id",
                "sql": "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_lightrag_doc_status_workspace_id ON LIGHTRAG_DOC_STATUS (workspace, id)",
                "description": "Index for workspace + id sorting",
            },
            {
                "name": "idx_lightrag_doc_status_workspace_file_path",
                "sql": "CREATE INDEX CONCURRENTLY IF NOT EXISTS idx_lightrag_doc_status_workspace_file_path ON LIGHTRAG_DOC_STATUS (workspace, file_path)",
                "description": "Index for workspace + file_path sorting",
            },
        ]

        # Fetch all existing index names in one query instead of N separate checks.
        index_names = [idx["name"] for idx in indexes]
        check_sql = """
            SELECT indexname FROM pg_indexes
            WHERE tablename = 'lightrag_doc_status'
            AND indexname = ANY($1)
        """
        try:
            rows = await self.query(check_sql, [index_names], multirows=True)
            existing_names = {row["indexname"] for row in (rows or [])}
        except asyncpg.PostgresError as e:
            logger.warning(
                f"[{self.workspace}] Failed to query existing pagination indexes "
                f"({type(e).__name__}), will attempt to create all: {e}"
            )
            existing_names = set()

        for index in indexes:
            if index["name"] in existing_names:
                logger.debug(f"Index already exists: {index['name']}")
                continue
            try:
                logger.info(f"Creating pagination index: {index['description']}")
                await self.execute(index["sql"])
                logger.info(f"Successfully created index: {index['name']}")
            except asyncpg.PostgresError as e:
                logger.warning(
                    f"Failed to create index {index['name']} ({type(e).__name__}): {e}"
                )

    async def _create_vector_index(self, table_name: str, embedding_dim: int):
        """
        Create vector index for a specific table.

        Args:
            table_name: Name of the table to create index on
            embedding_dim: Embedding dimension for the vector column
        """
        if not self.vector_index_type:
            return

        create_sql = {
            "HNSW": f"""
                CREATE INDEX {{vector_index_name}}
                ON {{table_name}} USING hnsw (content_vector vector_cosine_ops)
                WITH (m = {self.hnsw_m}, ef_construction = {self.hnsw_ef})
            """,
            "HNSW_HALFVEC": f"""
                CREATE INDEX {{vector_index_name}}
                ON {{table_name}} USING hnsw (content_vector halfvec_cosine_ops)
                WITH (m = {self.hnsw_m}, ef_construction = {self.hnsw_ef})
            """,
            "IVFFLAT": f"""
                CREATE INDEX {{vector_index_name}}
                ON {{table_name}} USING ivfflat (content_vector vector_cosine_ops)
                WITH (lists = {self.ivfflat_lists})
            """,
            "VCHORDRQ": f"""
                CREATE INDEX {{vector_index_name}}
                ON {{table_name}} USING vchordrq (content_vector vector_cosine_ops)
                {f"WITH (options = $${self.vchordrq_build_options}$$)" if self.vchordrq_build_options else ""}
            """,
        }

        if self.vector_index_type not in create_sql:
            logger.warning(
                f"Unsupported vector index type: {self.vector_index_type}. "
                "Supported types: HNSW, HNSW_HALFVEC, IVFFLAT, VCHORDRQ"
            )
            return
        # Outside the try below, which logs and swallows DDL failures.
        _check_vector_index_dimension(self.vector_index_type, embedding_dim)

        k = table_name
        # Use _safe_index_name to avoid PostgreSQL's 63-byte identifier truncation
        index_suffix = f"{self.vector_index_type.lower()}_cosine"
        vector_index_name = _safe_index_name(k, index_suffix)
        check_vector_index_sql = f"""
            SELECT 1 FROM pg_indexes
            WHERE indexname = '{vector_index_name}' AND tablename = '{k.lower()}'
        """
        if self.vector_index_type == "HNSW_HALFVEC":
            column_type = "HALFVEC"
        else:
            column_type = "VECTOR"
        try:
            vector_index_exists = await self.query(check_vector_index_sql)
            if not vector_index_exists:
                for suffix in _VECTOR_INDEX_SUFFIXES:
                    if suffix == index_suffix:
                        continue
                    old_name = _safe_index_name(k, suffix)
                    await self.execute(f"DROP INDEX IF EXISTS {old_name}")
                alter_sql = f"ALTER TABLE {k} ALTER COLUMN content_vector TYPE {column_type}({embedding_dim})"
                await self.execute(alter_sql)
                logger.debug(f"Ensured vector dimension for {k}")
                logger.info(
                    f"Creating {self.vector_index_type} index {vector_index_name} on table {k}"
                )
                await self.execute(
                    create_sql[self.vector_index_type].format(
                        vector_index_name=vector_index_name, table_name=k
                    )
                )
                logger.info(
                    f"Successfully created vector index {vector_index_name} on table {k}"
                )
            else:
                logger.info(
                    f"{self.vector_index_type} vector index {vector_index_name} already exists on table {k}"
                )
        except Exception as e:
            logger.error(f"Failed to create vector index on table {k}, Got: {e}")

    async def query(
        self,
        sql: str,
        params: list[Any] | None = None,
        multirows: bool = False,
        with_age: bool = False,
        graph_name: str | None = None,
        timing_label: str | None = None,
        iterative_scan: bool = False,
        ann_top_k: int | None = None,
    ) -> dict[str, Any] | None | list[dict[str, Any]]:
        """Run ``sql`` and return its row(s).

        ``iterative_scan=True`` marks an ANN vector query: it then runs through
        ``_fetch_with_iterative_scan``, and ``ann_top_k`` (its ``LIMIT``) sizes
        the HNSW candidate list. ``ann_top_k`` is ignored otherwise.
        """

        async def _operation(connection: asyncpg.Connection) -> Any:
            prepared_params = tuple(params) if params else ()
            fetch_start = time.perf_counter()
            if iterative_scan:
                rows = await self._fetch_with_iterative_scan(
                    connection, sql, prepared_params, top_k=ann_top_k
                )
            elif prepared_params:
                rows = await connection.fetch(sql, *prepared_params)
            else:
                rows = await connection.fetch(sql)
            fetch_elapsed = time.perf_counter() - fetch_start

            if timing_label:
                performance_timing_log(
                    "[%s] connection.fetch completed in %.4fs row_count=%s",
                    timing_label,
                    fetch_elapsed,
                    len(rows),
                )

            conversion_start = time.perf_counter()

            if multirows:
                if rows:
                    columns = [col for col in rows[0].keys()]
                    converted_rows = [dict(zip(columns, row)) for row in rows]
                else:
                    converted_rows = []

                if timing_label:
                    conversion_elapsed = time.perf_counter() - conversion_start
                    performance_timing_log(
                        "[%s] result conversion completed in %.4fs multirows=%s",
                        timing_label,
                        conversion_elapsed,
                        True,
                    )
                return converted_rows

            if rows:
                columns = rows[0].keys()
                converted_row = dict(zip(columns, rows[0]))
            else:
                converted_row = None

            if timing_label:
                conversion_elapsed = time.perf_counter() - conversion_start
                performance_timing_log(
                    "[%s] result conversion completed in %.4fs multirows=%s",
                    timing_label,
                    conversion_elapsed,
                    False,
                )
            if converted_row is not None:
                return converted_row
            return None

        try:
            return await self._run_with_retry(
                _operation,
                with_age=with_age,
                graph_name=graph_name,
                timing_label=timing_label,
            )
        except Exception as e:
            logger.error(f"PostgreSQL database, error:{e}")
            raise

    async def check_table_exists(self, table_name: str) -> bool:
        """Check if a table exists in PostgreSQL database

        Args:
            table_name: Name of the table to check

        Returns:
            bool: True if table exists, False otherwise
        """
        query = "SELECT to_regclass($1) IS NOT NULL AS exists"
        result = await self.query(query, [table_name.lower()])
        return result.get("exists", False) if result else False

    async def execute(
        self,
        sql: str,
        data: dict[str, Any] | None = None,
        upsert: bool = False,
        ignore_if_exists: bool = False,
        with_age: bool = False,
        graph_name: str | None = None,
        timing_label: str | None = None,
    ):
        async def _operation(connection: asyncpg.Connection) -> Any:
            prepared_values = tuple(data.values()) if data else ()
            execute_start = time.perf_counter()
            try:
                if not data:
                    result = await connection.execute(sql)
                else:
                    result = await connection.execute(sql, *prepared_values)
            except (
                asyncpg.exceptions.UniqueViolationError,
                asyncpg.exceptions.DuplicateTableError,
                asyncpg.exceptions.DuplicateObjectError,
                asyncpg.exceptions.InvalidSchemaNameError,
            ) as e:
                if ignore_if_exists:
                    logger.debug("PostgreSQL, ignoring duplicate during execute: %r", e)
                    result = None
                elif upsert:
                    logger.info(
                        "PostgreSQL, duplicate detected but treated as upsert success: %r",
                        e,
                    )
                    result = None
                else:
                    raise
            except Exception:
                if timing_label:
                    performance_timing_log(
                        "[%s] connection.execute failed after %.4fs",
                        timing_label,
                        time.perf_counter() - execute_start,
                    )
                raise
            if timing_label:
                performance_timing_log(
                    "[%s] connection.execute completed in %.4fs result=%s",
                    timing_label,
                    time.perf_counter() - execute_start,
                    result,
                )
            return result

        try:
            await self._run_with_retry(
                _operation,
                with_age=with_age,
                graph_name=graph_name,
                timing_label=timing_label,
            )
        except Exception as e:
            logger.error(f"PostgreSQL database,\nsql:{sql},\ndata:{data},\nerror:{e}")
            raise


class ClientManager:
    """Manage the process-wide PostgreSQL client pool shared by PG storages.

    The first successful initialization defines the pool configuration for the
    lifetime of the shared client. Reusing it with a different migration policy
    or vector storage setup is not supported and raises a fail-fast error.
    """

    _instances: dict[str, Any] = {
        "db": None,
        "ref_count": 0,
        "vector_signature": None,
    }
    _lock = asyncio.Lock()

    @staticmethod
    def get_config(vector_storage: str | None = None) -> dict[str, Any]:
        config = configparser.ConfigParser()
        config.read("config.ini", "utf-8")

        return {
            "auto_migrate": _postgres_auto_migrate(
                os.environ.get(
                    "POSTGRES_AUTO_MIGRATE",
                    config.get("postgres", "auto_migrate", fallback="true"),
                )
            ),
            "host": os.environ.get(
                "POSTGRES_HOST",
                config.get("postgres", "host", fallback="localhost"),
            ),
            "port": os.environ.get(
                "POSTGRES_PORT", config.get("postgres", "port", fallback=5432)
            ),
            "user": os.environ.get(
                "POSTGRES_USER", config.get("postgres", "user", fallback="postgres")
            ),
            "password": os.environ.get(
                "POSTGRES_PASSWORD",
                config.get("postgres", "password", fallback=None),
            ),
            "database": os.environ.get(
                "POSTGRES_DATABASE",
                config.get("postgres", "database", fallback="postgres"),
            ),
            "workspace": os.environ.get(
                "POSTGRES_WORKSPACE",
                config.get("postgres", "workspace", fallback=None),
            ),
            "max_connections": os.environ.get(
                "POSTGRES_MAX_CONNECTIONS",
                config.get("postgres", "max_connections", fallback=50),
            ),
            # SSL configuration
            "ssl_mode": os.environ.get(
                "POSTGRES_SSL_MODE",
                config.get("postgres", "ssl_mode", fallback=None),
            ),
            "ssl_cert": os.environ.get(
                "POSTGRES_SSL_CERT",
                config.get("postgres", "ssl_cert", fallback=None),
            ),
            "ssl_key": os.environ.get(
                "POSTGRES_SSL_KEY",
                config.get("postgres", "ssl_key", fallback=None),
            ),
            "ssl_root_cert": os.environ.get(
                "POSTGRES_SSL_ROOT_CERT",
                config.get("postgres", "ssl_root_cert", fallback=None),
            ),
            "ssl_crl": os.environ.get(
                "POSTGRES_SSL_CRL",
                config.get("postgres", "ssl_crl", fallback=None),
            ),
            # Vector configuration: derived from the vector storage backend in use.
            # PGVectorStorage requires pgvector; all other backends — and an
            # unspecified one — do not.
            #
            # There is deliberately NO `None -> True` special case. That was the
            # last surviving default of the removed POSTGRES_ENABLE_VECTOR env var
            # (which defaulted to "true"), and it meant "I don't know which vector
            # backend is in use" was answered with the most demanding option:
            # require an extension nobody asked for. It cost two workarounds
            # elsewhere in the tree — PGTableGraphStorage had to pass a sentinel
            # backend name to avoid demanding pgvector on stock PostgreSQL, and
            # tools/rebuild_vdb.py had to populate vector_storage defensively — so
            # an unspecified backend now means no pgvector. A storage that does
            # need it says so itself: see PGVectorStorage.initialize.
            "enable_vector": vector_storage == "PGVectorStorage",
            "vector_index_type": os.environ.get(
                "POSTGRES_VECTOR_INDEX_TYPE",
                config.get("postgres", "vector_index_type", fallback="HNSW"),
            ),
            "hnsw_m": int(
                os.environ.get(
                    "POSTGRES_HNSW_M",
                    config.get("postgres", "hnsw_m", fallback="16"),
                )
            ),
            "hnsw_ef": int(
                os.environ.get(
                    "POSTGRES_HNSW_EF",
                    config.get("postgres", "hnsw_ef", fallback="64"),
                )
            ),
            "ivfflat_lists": int(
                os.environ.get(
                    "POSTGRES_IVFFLAT_LISTS",
                    config.get("postgres", "ivfflat_lists", fallback="100"),
                )
            ),
            "vchordrq_build_options": os.environ.get(
                "POSTGRES_VCHORDRQ_BUILD_OPTIONS",
                config.get("postgres", "vchordrq_build_options", fallback=""),
            ),
            "vchordrq_probes": os.environ.get(
                "POSTGRES_VCHORDRQ_PROBES",
                config.get("postgres", "vchordrq_probes", fallback=""),
            ),
            "vchordrq_epsilon": float(
                os.environ.get(
                    "POSTGRES_VCHORDRQ_EPSILON",
                    config.get("postgres", "vchordrq_epsilon", fallback="1.9"),
                )
            ),
            # Server settings for Supabase
            "server_settings": os.environ.get(
                "POSTGRES_SERVER_SETTINGS",
                config.get("postgres", "server_options", fallback=None),
            ),
            "statement_cache_size": os.environ.get(
                "POSTGRES_STATEMENT_CACHE_SIZE",
                config.get("postgres", "statement_cache_size", fallback=None),
            ),
            # Connection retry configuration
            "connection_retry_attempts": min(
                100,  # Increased from 10 to 100 for long-running operations
                int(
                    os.environ.get(
                        "POSTGRES_CONNECTION_RETRIES",
                        config.get("postgres", "connection_retries", fallback=10),
                    )
                ),
            ),
            "connection_retry_backoff": min(
                300.0,  # Increased from 5.0 to 300.0 (5 minutes) for PG switchover scenarios
                float(
                    os.environ.get(
                        "POSTGRES_CONNECTION_RETRY_BACKOFF",
                        config.get(
                            "postgres", "connection_retry_backoff", fallback=3.0
                        ),
                    )
                ),
            ),
            "connection_retry_backoff_max": min(
                600.0,  # Increased from 60.0 to 600.0 (10 minutes) for PG switchover scenarios
                float(
                    os.environ.get(
                        "POSTGRES_CONNECTION_RETRY_BACKOFF_MAX",
                        config.get(
                            "postgres",
                            "connection_retry_backoff_max",
                            fallback=30.0,
                        ),
                    )
                ),
            ),
            "pool_close_timeout": min(
                30.0,
                float(
                    os.environ.get(
                        "POSTGRES_POOL_CLOSE_TIMEOUT",
                        config.get("postgres", "pool_close_timeout", fallback=5.0),
                    )
                ),
            ),
        }

    @classmethod
    def _build_vector_signature(
        cls, config: dict[str, Any], vector_storage: str | None
    ) -> dict[str, Any]:
        signature = {
            "auto_migrate": config.get("auto_migrate", True),
            "vector_storage": vector_storage,
            "enable_vector": config["enable_vector"],
        }
        if config["enable_vector"]:
            signature.update(
                {
                    "vector_index_type": config["vector_index_type"],
                    "hnsw_m": config["hnsw_m"],
                    "hnsw_ef": config["hnsw_ef"],
                    "ivfflat_lists": config["ivfflat_lists"],
                    "vchordrq_build_options": config["vchordrq_build_options"],
                    "vchordrq_probes": config["vchordrq_probes"],
                    "vchordrq_epsilon": config["vchordrq_epsilon"],
                }
            )
        return signature

    @classmethod
    def _assert_compatible_vector_signature(
        cls, requested_signature: dict[str, Any]
    ) -> None:
        active_signature = cls._instances["vector_signature"]
        if active_signature is None or active_signature == requested_signature:
            return

        raise RuntimeError(
            "PostgreSQL client pool is process-wide and already initialized with "
            f"vector settings {active_signature}. Received incompatible settings "
            f"{requested_signature}. Multiple LightRAG instances with different "
            "PostgreSQL/vector storage configurations are not supported in the "
            "same process."
        )

    @classmethod
    async def get_client(cls, vector_storage: str | None = None) -> PostgreSQLDB:
        """Return the shared PostgreSQL client for all PG storages in this process.

        The first caller fixes the migration policy and vector pool configuration.
        Later calls must provide compatible settings or a RuntimeError is raised.
        """
        async with cls._lock:
            config = ClientManager.get_config(vector_storage=vector_storage)
            requested_signature = cls._build_vector_signature(config, vector_storage)
            if cls._instances["db"] is None:
                db = PostgreSQLDB(config)
                try:
                    await db.initdb()
                    await db.check_tables()
                except BaseException:
                    # A failed validator must not publish or leak an unowned pool.
                    if db.pool is not None:
                        try:
                            await asyncio.wait_for(
                                db.pool.close(), timeout=db.pool_close_timeout
                            )
                        except BaseException:
                            db.pool.terminate()
                        db.pool = None
                    raise
                cls._instances["db"] = db
                cls._instances["ref_count"] = 0
                cls._instances["vector_signature"] = requested_signature
            else:
                cls._assert_compatible_vector_signature(requested_signature)
            cls._instances["ref_count"] += 1
            return cls._instances["db"]

    @classmethod
    async def release_client(cls, db: PostgreSQLDB):
        async with cls._lock:
            if db is not None:
                if db is cls._instances["db"]:
                    cls._instances["ref_count"] -= 1
                    if cls._instances["ref_count"] == 0:
                        if db.pool is not None:
                            await db.pool.close()
                        logger.info("Closed PostgreSQL database connection pool")
                        cls._instances["db"] = None
                        cls._instances["vector_signature"] = None
                else:
                    if db.pool is not None:
                        await db.pool.close()


_CONFIG_ROW_COLUMNS = frozenset({"_id", "create_time", "update_time"})


def _config_row_payload(row: dict[str, Any]) -> dict[str, Any]:
    """The part of a configuration KV row that goes into the JSONB column.

    The storage-managed timestamps and the ``_id`` mirror are columns on
    ``LIGHTRAG_CONFIG``; everything else (``schema_version``, ``workspace``,
    ``updated_at``, ``updated_by``, ``value``) is the payload, kept whole so a
    key added to the row shape later needs no DDL.
    """
    return {k: v for k, v in row.items() if k not in _CONFIG_ROW_COLUMNS}


def _decode_chunk_kg_refs_row(row: dict[str, Any]) -> None:
    """Decode a ``LIGHTRAG_CHUNK_KG_REFS`` result in place: both JSONB
    columns back to lists, like the anchor namespaces' reads."""
    for column in ("entity_names", "relation_pairs"):
        value = row.get(column)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                value = []
        row[column] = value if isinstance(value, list) else []
    create_time = row.get("create_time", 0)
    update_time = row.get("update_time", 0)
    row["create_time"] = create_time
    row["update_time"] = create_time if update_time == 0 else update_time


def _config_row_from_pg(row: dict[str, Any]) -> dict[str, Any]:
    """Rebuild the KV row a caller expects from a ``LIGHTRAG_CONFIG`` result."""
    payload = row.get("value")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            payload = {}
    if not isinstance(payload, dict):
        payload = {}
    create_time = row.get("create_time", 0) or 0
    update_time = row.get("update_time", 0) or 0
    rebuilt = dict(payload)
    rebuilt["id"] = row.get("id")
    rebuilt["_id"] = row.get("id")
    rebuilt["create_time"] = create_time
    rebuilt["update_time"] = create_time if update_time == 0 else update_time
    return rebuilt


@final
@dataclass
class PGKVStorage(BaseKVStorage):
    db: PostgreSQLDB = field(default=None)

    supports_strict_point_reads: ClassVar[bool] = True

    def __post_init__(self):
        if self.namespace == NameSpace.KV_STORE_CONFIG:
            # The configuration container is named in CODE. On PostgreSQL that
            # name is the table ``LIGHTRAG_CONFIG`` plus a fixed value in its
            # partition column -- which is called ``workspace`` for the DDL's
            # sake and is NOT one: nothing validates it, no caller chooses it,
            # and POSTGRES_WORKSPACE does not reach it (see ``initialize``).
            # Two deployments sharing one database are told apart by the row
            # KEY, whose scope is the business workspace the row is about.
            self.workspace = CONFIG_CONTAINER_TAG
        else:
            validate_workspace(self.workspace)
        self._max_batch_size = 200  # DB batch size, independent of embedding batch size
        (
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
            self._max_delete_records_per_batch,
        ) = _resolve_pg_batch_limits()

    async def initialize(self):
        async with get_data_init_lock():
            if self.db is None:
                self.db = await ClientManager.get_client(
                    vector_storage=self.global_config.get("vector_storage")
                )

            # Implement workspace priority: PostgreSQLDB.workspace > self.workspace > "default"
            if self.namespace == NameSpace.KV_STORE_CONFIG:
                # Fixed in __post_init__ and not configurable: POSTGRES_WORKSPACE
                # remaps tenant data, never the configuration container.
                pass
            elif self.db.workspace:
                # Use PostgreSQLDB's workspace (highest priority)
                logger.info(
                    f"Using PG_WORKSPACE environment variable: '{self.db.workspace}' (overriding '{self.workspace}/{self.namespace}')"
                )
                self.workspace = self.db.workspace
            elif hasattr(self, "workspace") and self.workspace:
                # Use storage class's workspace (medium priority)
                pass
            else:
                # Use "default" for compatibility (lowest priority)
                self.workspace = "default"

    async def finalize(self):
        if self.db is not None:
            await ClientManager.release_client(self.db)
            self.db = None

    ################ QUERY METHODS ################
    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get data by id."""
        sql = SQL_TEMPLATES["get_by_id_" + self.namespace]
        params = {"workspace": self.workspace, "id": id}
        response = await self.db.query(sql, list(params.values()))

        if response and is_namespace(self.namespace, NameSpace.KV_STORE_TEXT_CHUNKS):
            # Parse llm_cache_list JSON string back to list
            llm_cache_list = response.get("llm_cache_list", [])
            if isinstance(llm_cache_list, str):
                try:
                    llm_cache_list = json.loads(llm_cache_list)
                except json.JSONDecodeError:
                    llm_cache_list = []
            response["llm_cache_list"] = llm_cache_list

            # Parse heading JSON string back to dict; normalize None/missing to {}
            heading = response.get("heading")
            if isinstance(heading, str):
                try:
                    heading = json.loads(heading)
                except json.JSONDecodeError:
                    heading = {}
            if not isinstance(heading, dict):
                heading = {}
            response["heading"] = heading

            # Parse sidecar JSON string back to dict; normalize None/missing to {}
            sidecar = response.get("sidecar")
            if isinstance(sidecar, str):
                try:
                    sidecar = json.loads(sidecar)
                except json.JSONDecodeError:
                    sidecar = {}
            if not isinstance(sidecar, dict):
                sidecar = {}
            response["sidecar"] = sidecar

            create_time = response.get("create_time", 0)
            update_time = response.get("update_time", 0)
            response["create_time"] = create_time
            response["update_time"] = create_time if update_time == 0 else update_time

        if response and is_namespace(self.namespace, NameSpace.KV_STORE_FULL_DOCS):
            # Parse chunk_options JSON string back to dict; normalize None/missing to {}
            chunk_options = response.get("chunk_options")
            if isinstance(chunk_options, str):
                try:
                    chunk_options = json.loads(chunk_options)
                except json.JSONDecodeError:
                    chunk_options = {}
            if not isinstance(chunk_options, dict):
                chunk_options = {}
            response["chunk_options"] = chunk_options

        # Special handling for LLM cache to ensure compatibility with _get_cached_extraction_results
        if response and is_namespace(
            self.namespace, NameSpace.KV_STORE_LLM_RESPONSE_CACHE
        ):
            create_time = response.get("create_time", 0)
            update_time = response.get("update_time", 0)
            # Parse queryparam JSON string back to dict
            queryparam = response.get("queryparam")
            if isinstance(queryparam, str):
                try:
                    queryparam = json.loads(queryparam)
                except json.JSONDecodeError:
                    queryparam = None
            # Map field names for compatibility (mode field removed)
            response = {
                **response,
                "return": response.get("return_value", ""),
                "cache_type": response.get("cache_type"),
                "original_prompt": response.get("original_prompt", ""),
                "chunk_id": response.get("chunk_id"),
                "queryparam": queryparam,
                "create_time": create_time,
                "update_time": create_time if update_time == 0 else update_time,
            }

        # Special handling for FULL_ENTITIES namespace
        if response and is_namespace(self.namespace, NameSpace.KV_STORE_FULL_ENTITIES):
            # Parse entity_names JSON string back to list
            entity_names = response.get("entity_names", [])
            if isinstance(entity_names, str):
                try:
                    entity_names = json.loads(entity_names)
                except json.JSONDecodeError:
                    entity_names = []
            response["entity_names"] = entity_names
            create_time = response.get("create_time", 0)
            update_time = response.get("update_time", 0)
            response["create_time"] = create_time
            response["update_time"] = create_time if update_time == 0 else update_time

        # Special handling for FULL_RELATIONS namespace
        if response and is_namespace(self.namespace, NameSpace.KV_STORE_FULL_RELATIONS):
            # Parse relation_pairs JSON string back to list
            relation_pairs = response.get("relation_pairs", [])
            if isinstance(relation_pairs, str):
                try:
                    relation_pairs = json.loads(relation_pairs)
                except json.JSONDecodeError:
                    relation_pairs = []
            response["relation_pairs"] = relation_pairs
            create_time = response.get("create_time", 0)
            update_time = response.get("update_time", 0)
            response["create_time"] = create_time
            response["update_time"] = create_time if update_time == 0 else update_time

        # Special handling for CHUNK_KG_REFS namespace
        if response and is_namespace(self.namespace, NameSpace.KV_STORE_CHUNK_KG_REFS):
            _decode_chunk_kg_refs_row(response)

        # Special handling for ENTITY_CHUNKS namespace
        if response and is_namespace(self.namespace, NameSpace.KV_STORE_ENTITY_CHUNKS):
            # Parse chunk_ids JSON string back to list
            chunk_ids = response.get("chunk_ids", [])
            if isinstance(chunk_ids, str):
                try:
                    chunk_ids = json.loads(chunk_ids)
                except json.JSONDecodeError:
                    chunk_ids = []
            response["chunk_ids"] = chunk_ids
            create_time = response.get("create_time", 0)
            update_time = response.get("update_time", 0)
            response["create_time"] = create_time
            response["update_time"] = create_time if update_time == 0 else update_time

        # Special handling for RELATION_CHUNKS namespace
        if response and is_namespace(
            self.namespace, NameSpace.KV_STORE_RELATION_CHUNKS
        ):
            # Parse chunk_ids JSON string back to list
            chunk_ids = response.get("chunk_ids", [])
            if isinstance(chunk_ids, str):
                try:
                    chunk_ids = json.loads(chunk_ids)
                except json.JSONDecodeError:
                    chunk_ids = []
            response["chunk_ids"] = chunk_ids
            create_time = response.get("create_time", 0)
            update_time = response.get("update_time", 0)
            response["create_time"] = create_time
            response["update_time"] = create_time if update_time == 0 else update_time

        if response and is_namespace(self.namespace, NameSpace.KV_STORE_CONFIG):
            response = _config_row_from_pg(response)

        return response if response else None

    async def get_by_id_strict(self, id: str) -> dict[str, Any] | None:
        """Strict point read: complete-or-raise (base contract).

        ``db.query`` propagates every asyncpg transport/server error (nothing
        in this class swallows it), so a ``None`` from the legacy read is a
        positively confirmed absence — safe for callers that take destructive
        action on a miss.
        """
        return await self.get_by_id(id)

    # Query by id
    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get data by ids"""
        if not ids:
            return []

        sql = SQL_TEMPLATES["get_by_ids_" + self.namespace]
        params = {"workspace": self.workspace, "ids": ids}
        results = await self.db.query(sql, list(params.values()), multirows=True)

        def _order_results(
            rows: list[dict[str, Any]] | None,
        ) -> list[dict[str, Any] | None]:
            """Preserve the caller requested ordering for bulk id lookups."""
            if not rows:
                return [None for _ in ids]

            id_map: dict[str, dict[str, Any]] = {}
            for row in rows:
                if row is None:
                    continue
                row_id = row.get("id")
                if row_id is not None:
                    id_map[str(row_id)] = row

            ordered: list[dict[str, Any] | None] = []
            for requested_id in ids:
                ordered.append(id_map.get(str(requested_id)))
            return ordered

        if results and is_namespace(self.namespace, NameSpace.KV_STORE_TEXT_CHUNKS):
            # Parse llm_cache_list / heading / sidecar JSON strings for each result
            for result in results:
                llm_cache_list = result.get("llm_cache_list", [])
                if isinstance(llm_cache_list, str):
                    try:
                        llm_cache_list = json.loads(llm_cache_list)
                    except json.JSONDecodeError:
                        llm_cache_list = []
                result["llm_cache_list"] = llm_cache_list

                heading = result.get("heading")
                if isinstance(heading, str):
                    try:
                        heading = json.loads(heading)
                    except json.JSONDecodeError:
                        heading = {}
                if not isinstance(heading, dict):
                    heading = {}
                result["heading"] = heading

                sidecar = result.get("sidecar")
                if isinstance(sidecar, str):
                    try:
                        sidecar = json.loads(sidecar)
                    except json.JSONDecodeError:
                        sidecar = {}
                if not isinstance(sidecar, dict):
                    sidecar = {}
                result["sidecar"] = sidecar

                create_time = result.get("create_time", 0)
                update_time = result.get("update_time", 0)
                result["create_time"] = create_time
                result["update_time"] = create_time if update_time == 0 else update_time

        if results and is_namespace(self.namespace, NameSpace.KV_STORE_FULL_DOCS):
            for result in results:
                chunk_options = result.get("chunk_options")
                if isinstance(chunk_options, str):
                    try:
                        chunk_options = json.loads(chunk_options)
                    except json.JSONDecodeError:
                        chunk_options = {}
                if not isinstance(chunk_options, dict):
                    chunk_options = {}
                result["chunk_options"] = chunk_options

        # Special handling for LLM cache to ensure compatibility with _get_cached_extraction_results
        if results and is_namespace(
            self.namespace, NameSpace.KV_STORE_LLM_RESPONSE_CACHE
        ):
            processed_results = []
            for row in results:
                create_time = row.get("create_time", 0)
                update_time = row.get("update_time", 0)
                # Parse queryparam JSON string back to dict
                queryparam = row.get("queryparam")
                if isinstance(queryparam, str):
                    try:
                        queryparam = json.loads(queryparam)
                    except json.JSONDecodeError:
                        queryparam = None
                # Map field names for compatibility (mode field removed)
                processed_row = {
                    **row,
                    "return": row.get("return_value", ""),
                    "cache_type": row.get("cache_type"),
                    "original_prompt": row.get("original_prompt", ""),
                    "chunk_id": row.get("chunk_id"),
                    "queryparam": queryparam,
                    "create_time": create_time,
                    "update_time": create_time if update_time == 0 else update_time,
                }
                processed_results.append(processed_row)
            return _order_results(processed_results)

        # Special handling for FULL_ENTITIES namespace
        if results and is_namespace(self.namespace, NameSpace.KV_STORE_FULL_ENTITIES):
            for result in results:
                # Parse entity_names JSON string back to list
                entity_names = result.get("entity_names", [])
                if isinstance(entity_names, str):
                    try:
                        entity_names = json.loads(entity_names)
                    except json.JSONDecodeError:
                        entity_names = []
                result["entity_names"] = entity_names
                create_time = result.get("create_time", 0)
                update_time = result.get("update_time", 0)
                result["create_time"] = create_time
                result["update_time"] = create_time if update_time == 0 else update_time

        # Special handling for FULL_RELATIONS namespace
        if results and is_namespace(self.namespace, NameSpace.KV_STORE_FULL_RELATIONS):
            for result in results:
                # Parse relation_pairs JSON string back to list
                relation_pairs = result.get("relation_pairs", [])
                if isinstance(relation_pairs, str):
                    try:
                        relation_pairs = json.loads(relation_pairs)
                    except json.JSONDecodeError:
                        relation_pairs = []
                result["relation_pairs"] = relation_pairs
                create_time = result.get("create_time", 0)
                update_time = result.get("update_time", 0)
                result["create_time"] = create_time
                result["update_time"] = create_time if update_time == 0 else update_time

        # Special handling for CHUNK_KG_REFS namespace
        if results and is_namespace(self.namespace, NameSpace.KV_STORE_CHUNK_KG_REFS):
            for result in results:
                if result:
                    _decode_chunk_kg_refs_row(result)

        # Special handling for ENTITY_CHUNKS namespace
        if results and is_namespace(self.namespace, NameSpace.KV_STORE_ENTITY_CHUNKS):
            for result in results:
                # Parse chunk_ids JSON string back to list
                chunk_ids = result.get("chunk_ids", [])
                if isinstance(chunk_ids, str):
                    try:
                        chunk_ids = json.loads(chunk_ids)
                    except json.JSONDecodeError:
                        chunk_ids = []
                result["chunk_ids"] = chunk_ids
                create_time = result.get("create_time", 0)
                update_time = result.get("update_time", 0)
                result["create_time"] = create_time
                result["update_time"] = create_time if update_time == 0 else update_time

        # Special handling for RELATION_CHUNKS namespace
        if results and is_namespace(self.namespace, NameSpace.KV_STORE_RELATION_CHUNKS):
            for result in results:
                # Parse chunk_ids JSON string back to list
                chunk_ids = result.get("chunk_ids", [])
                if isinstance(chunk_ids, str):
                    try:
                        chunk_ids = json.loads(chunk_ids)
                    except json.JSONDecodeError:
                        chunk_ids = []
                result["chunk_ids"] = chunk_ids
                create_time = result.get("create_time", 0)
                update_time = result.get("update_time", 0)
                result["create_time"] = create_time
                result["update_time"] = create_time if update_time == 0 else update_time

        if results and is_namespace(self.namespace, NameSpace.KV_STORE_CONFIG):
            results = [_config_row_from_pg(row) if row else row for row in results]

        return _order_results(results)

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """Filter out duplicated content"""
        if not keys:
            return set()

        table_name = namespace_to_table_name(self.namespace)
        sql = f"SELECT id FROM {table_name} WHERE workspace=$1 AND id = ANY($2)"
        params = {"workspace": self.workspace, "ids": list(keys)}
        try:
            res = await self.db.query(sql, list(params.values()), multirows=True)
            if res:
                exist_keys = [key["id"] for key in res]
            else:
                exist_keys = []
            new_keys = set([s for s in keys if s not in exist_keys])
            return new_keys
        except Exception as e:
            logger.error(
                f"[{self.workspace}] PostgreSQL database,\nsql:{sql},\nparams:{params},\nerror:{e}"
            )
            raise

    ################ INSERT METHODS ################
    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        logger.debug(f"[{self.workspace}] Inserting {len(data)} to {self.namespace}")
        if not data:
            return

        timing_label = f"{self.workspace} PGKVStorage.upsert[{self.namespace}]"
        total_start = time.perf_counter()
        performance_timing_log(
            "[%s] start records=%s max_batch_size=%s",
            timing_label,
            len(data),
            self._max_batch_size,
        )

        batch_values: list[tuple] = []
        upsert_sql = ""
        batch_values_build_start = time.perf_counter()

        if is_namespace(self.namespace, NameSpace.KV_STORE_TEXT_CHUNKS):
            upsert_sql = SQL_TEMPLATES["upsert_text_chunk"]
            # Get current UTC time and convert to naive datetime for database storage
            current_time = datetime.datetime.now(timezone.utc).replace(tzinfo=None)
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (workspace, id, tokens, chunk_order_index,
                #   full_doc_id, content, file_path, llm_cache_list, heading, sidecar,
                #   create_time, update_time)
                batch_values.append(
                    (
                        self.workspace,
                        k,
                        v["tokens"],
                        v["chunk_order_index"],
                        v["full_doc_id"],
                        v["content"],
                        v["file_path"],
                        json.dumps(v.get("llm_cache_list", [])),
                        json.dumps(v.get("heading") or {}),
                        json.dumps(v.get("sidecar") or {}),
                        current_time,
                        current_time,
                    )
                )
                await _cooperative_yield(i)
        elif is_namespace(self.namespace, NameSpace.KV_STORE_FULL_DOCS):
            upsert_sql = SQL_TEMPLATES["upsert_doc_full"]
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (id, content, doc_name, workspace,
                #   sidecar_location, parse_format, content_hash, process_options,
                #   chunk_options, parse_engine)
                #
                # All pipeline-derived fields pass through untouched so the
                # SQL-level COALESCE guard in upsert_doc_full can distinguish
                # "caller did not supply" (None/'') from "caller supplied a
                # real value". The 'raw' default for parse_format is provided
                # by the column DDL on initial insert; do NOT default it here
                # or the COALESCE guard never triggers on subsequent partial
                # writes.
                batch_values.append(
                    (
                        k,
                        v["content"],
                        v.get("file_path", ""),
                        self.workspace,
                        v.get("sidecar_location"),
                        v.get("parse_format"),
                        v.get("content_hash"),
                        v.get("process_options"),
                        json.dumps(v.get("chunk_options") or {}),
                        v.get("parse_engine"),
                    )
                )
                await _cooperative_yield(i)
        elif is_namespace(self.namespace, NameSpace.KV_STORE_LLM_RESPONSE_CACHE):
            upsert_sql = SQL_TEMPLATES["upsert_llm_response_cache"]
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (workspace, id, original_prompt, return_value,
                #   chunk_id, cache_type, queryparam)
                batch_values.append(
                    (
                        self.workspace,
                        k,
                        v["original_prompt"],
                        v["return"],
                        v.get("chunk_id"),
                        v.get("cache_type", "extract"),
                        json.dumps(v.get("queryparam"))
                        if v.get("queryparam")
                        else None,
                    )
                )
                await _cooperative_yield(i)
        elif is_namespace(self.namespace, NameSpace.KV_STORE_FULL_ENTITIES):
            upsert_sql = SQL_TEMPLATES["upsert_full_entities"]
            # Get current UTC time and convert to naive datetime for database storage
            current_time = datetime.datetime.now(timezone.utc).replace(tzinfo=None)
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (workspace, id, entity_names, count,
                #   create_time, update_time)
                batch_values.append(
                    (
                        self.workspace,
                        k,
                        json.dumps(v["entity_names"]),
                        v["count"],
                        current_time,
                        current_time,
                    )
                )
                await _cooperative_yield(i)
        elif is_namespace(self.namespace, NameSpace.KV_STORE_FULL_RELATIONS):
            upsert_sql = SQL_TEMPLATES["upsert_full_relations"]
            # Get current UTC time and convert to naive datetime for database storage
            current_time = datetime.datetime.now(timezone.utc).replace(tzinfo=None)
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (workspace, id, relation_pairs, count,
                #   create_time, update_time)
                batch_values.append(
                    (
                        self.workspace,
                        k,
                        json.dumps(v["relation_pairs"]),
                        v["count"],
                        current_time,
                        current_time,
                    )
                )
                await _cooperative_yield(i)
        elif is_namespace(self.namespace, NameSpace.KV_STORE_ENTITY_CHUNKS):
            upsert_sql = SQL_TEMPLATES["upsert_entity_chunks"]
            # Get current UTC time and convert to naive datetime for database storage
            current_time = datetime.datetime.now(timezone.utc).replace(tzinfo=None)
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (workspace, id, chunk_ids, count,
                #   create_time, update_time)
                batch_values.append(
                    (
                        self.workspace,
                        k,
                        json.dumps(v["chunk_ids"]),
                        v["count"],
                        current_time,
                        current_time,
                    )
                )
                await _cooperative_yield(i)
        elif is_namespace(self.namespace, NameSpace.KV_STORE_RELATION_CHUNKS):
            upsert_sql = SQL_TEMPLATES["upsert_relation_chunks"]
            # Get current UTC time and convert to naive datetime for database storage
            current_time = datetime.datetime.now(timezone.utc).replace(tzinfo=None)
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (workspace, id, chunk_ids, count,
                #   create_time, update_time)
                batch_values.append(
                    (
                        self.workspace,
                        k,
                        json.dumps(v["chunk_ids"]),
                        v["count"],
                        current_time,
                        current_time,
                    )
                )
                await _cooperative_yield(i)
        elif is_namespace(self.namespace, NameSpace.KV_STORE_CHUNK_KG_REFS):
            upsert_sql = SQL_TEMPLATES["upsert_chunk_kg_refs"]
            current_time = datetime.datetime.now(timezone.utc).replace(tzinfo=None)
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (workspace, id, entity_names,
                #   relation_pairs, create_time, update_time)
                batch_values.append(
                    (
                        self.workspace,
                        k,
                        json.dumps(v["entity_names"]),
                        json.dumps(v["relation_pairs"]),
                        current_time,
                        current_time,
                    )
                )
                await _cooperative_yield(i)
        elif is_namespace(self.namespace, NameSpace.KV_STORE_CONFIG):
            upsert_sql = SQL_TEMPLATES["upsert_config"]
            for i, (k, v) in enumerate(data.items(), start=1):
                # Tuple order must match SQL: (workspace, id, value). The row
                # payload travels whole in the JSONB column; the storage-managed
                # timestamps and the ``_id`` mirror are columns, not payload.
                batch_values.append(
                    (self.workspace, k, json.dumps(_config_row_payload(v)))
                )
                await _cooperative_yield(i)
        else:
            logger.error(f"Unknown namespace: {self.namespace}")
            raise ValueError(f"Unknown namespace: {self.namespace}")

        # upsert_sql is always set here; unknown namespace raises ValueError above
        performance_timing_log(
            "[%s] batch_values build completed in %.4fs records=%s%s",
            timing_label,
            time.perf_counter() - batch_values_build_start,
            len(batch_values),
            _timing_details_suffix(namespace=self.namespace),
        )
        if batch_values:
            # Split into payload-byte (primary) / record-count (secondary)
            # bounded sub-batches to bound peak memory and transaction duration
            # (mirrors mongo_impl's _run_batched_bulk_write). asyncpg pipelines
            # each row in executemany, so the byte budget caps client-side
            # assembly rather than a single server message.
            batches = _chunk_by_budget(
                batch_values,
                _estimate_record_bytes,
                self._max_upsert_payload_bytes,
                self._max_upsert_records_per_batch,
            )
            num_batches = len(batches)
            log_prefix = f"[{self.workspace}] {self.namespace} upsert:"
            if num_batches > 1:
                logger.info(
                    f"{log_prefix} split into {num_batches} batches "
                    f"for {len(batch_values)} records"
                )
            for batch_index, (sub_batch, estimated_bytes) in enumerate(
                batches, start=1
            ):
                if (
                    len(sub_batch) == 1
                    and self._max_upsert_payload_bytes > 0
                    and estimated_bytes > self._max_upsert_payload_bytes
                ):
                    logger.warning(
                        f"{log_prefix} single record estimated {estimated_bytes} "
                        f"bytes exceeds {self._max_upsert_payload_bytes}"
                    )

                async def _batch_upsert(
                    connection: asyncpg.Connection,
                    _sql: str = upsert_sql,
                    _data: list[tuple] = sub_batch,
                    _batch_index: int = batch_index,
                    _num_batches: int = num_batches,
                ) -> None:
                    execute_start = time.perf_counter()
                    await connection.executemany(_sql, _data)
                    performance_timing_log(
                        "[%s] sub-batch %s/%s executemany completed in %.4fs batch_size=%s",
                        timing_label,
                        _batch_index,
                        _num_batches,
                        time.perf_counter() - execute_start,
                        len(_data),
                    )

                await self.db._run_with_retry(_batch_upsert, timing_label=timing_label)

            logger.debug(
                f"[{self.workspace}] Batch upserted {len(batch_values)} records to {self.namespace} "
                f"in {num_batches} sub-batches"
            )
        performance_timing_log(
            "[%s] total complete in %.4fs records=%s",
            timing_label,
            time.perf_counter() - total_start,
            len(batch_values),
        )

    async def index_done_callback(self) -> None:
        # PG handles persistence automatically
        pass

    async def is_empty(self) -> bool:
        """Check if the storage is empty for the current workspace and namespace

        Returns:
            bool: True if storage is empty, False otherwise
        """
        table_name = namespace_to_table_name(self.namespace)
        if not table_name:
            logger.error(
                f"[{self.workspace}] Unknown namespace for is_empty check: {self.namespace}"
            )
            return True

        sql = f"SELECT EXISTS(SELECT 1 FROM {table_name} WHERE workspace=$1 LIMIT 1) as has_data"

        try:
            result = await self.db.query(sql, [self.workspace])
            return not result.get("has_data", False) if result else True
        except Exception as e:
            logger.error(f"[{self.workspace}] Error checking if storage is empty: {e}")
            return True

    async def iter_rows(self, *, page_size: int = 200) -> AsyncIterator[dict[str, Any]]:
        """Stream every row (base contract) by keyset-paging the ids and
        reading each page through ``get_by_ids``, so every namespace's rows
        come out with the same per-namespace shaping a point read applies.
        Two round trips per page, and never a whole-table read."""
        table_name = namespace_to_table_name(self.namespace)
        if not table_name:
            raise ValueError(f"Unknown namespace: {self.namespace}")
        page_size = max(1, int(page_size))
        page_sql = (
            f"SELECT id FROM {table_name} WHERE workspace=$1 "
            f"AND ($2::text IS NULL OR id > $2::text) ORDER BY id LIMIT $3"
        )
        last_id: str | None = None
        while True:
            id_rows = await self.db.query(
                page_sql, [self.workspace, last_id, page_size], multirows=True
            )
            if not id_rows:
                return
            ids = [str(r["id"]) for r in id_rows if r and r.get("id") is not None]
            for row_id, row in zip(ids, await self.get_by_ids(ids)):
                if row is None:
                    continue
                row.setdefault("_id", row_id)
                yield row
            if len(id_rows) < page_size:
                return
            last_id = ids[-1]

    async def delete(self, ids: list[str]) -> None:
        """Delete specific records from storage by their IDs

        Args:
            ids (list[str]): List of document IDs to be deleted from storage

        Returns:
            None

        Raises:
            The database error, after logging it. Never swallow it: the
            document-deletion pipeline relies on the raise to keep the
            document's retry record instead of reporting a delete that did
            not happen.
        """
        if not ids:
            return
        if isinstance(ids, set):
            ids = list(ids)

        table_name = namespace_to_table_name(self.namespace)
        if not table_name:
            logger.error(
                f"[{self.workspace}] Unknown namespace for deletion: {self.namespace}"
            )
            return

        delete_sql = f"DELETE FROM {table_name} WHERE workspace=$1 AND id = ANY($2)"

        # Batch the id list so each statement's ANY($2) array stays bounded
        # (a non-positive cap disables batching). All batches run in ONE
        # transaction so a mid-delete failure rolls every batch back, preserving
        # the original single-statement all-or-nothing behaviour; _run_with_retry
        # re-runs the whole closure on transient errors (DELETE is idempotent).
        delete_batch_size = (
            self._max_delete_records_per_batch
            if self._max_delete_records_per_batch > 0
            else len(ids)
        )
        if len(ids) > delete_batch_size:
            logger.info(
                f"[{self.workspace}] {self.namespace} delete: {len(ids)} ids "
                f"split into batches (batch_size={delete_batch_size})"
            )

        async def _batch_delete(connection: asyncpg.Connection) -> None:
            async with connection.transaction():
                for i in range(0, len(ids), delete_batch_size):
                    await connection.execute(
                        delete_sql, self.workspace, ids[i : i + delete_batch_size]
                    )

        try:
            await self.db._run_with_retry(_batch_delete)
            logger.debug(
                f"[{self.workspace}] Successfully deleted {len(ids)} records from {self.namespace}"
            )
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error while deleting records from {self.namespace}: {e}"
            )
            raise

    async def delete_by_cache_types(self, cache_types: set[str]) -> int:
        """Delete the matching cache rows (base contract), durable on return.

        One parameterized statement. ``LIKE '%:%:%'`` plus ``split_part``
        reproduce ``parse_cache_key`` (at least two colons, the type between
        the first two), so no caller value is ever interpolated into the SQL.
        """
        if not cache_types:
            return 0
        table_name = namespace_to_table_name(self.namespace)
        if not table_name:
            raise ValueError(f"Unknown namespace: {self.namespace}")
        delete_sql = (
            f"DELETE FROM {table_name} WHERE workspace=$1 "
            "AND id LIKE '%:%:%' AND split_part(id, ':', 2) = ANY($2::text[])"
        )
        types = sorted(cache_types)

        async def _delete(connection: asyncpg.Connection) -> str:
            return await connection.execute(delete_sql, self.workspace, types)

        try:
            # asyncpg returns the command tag, e.g. "DELETE 12".
            status = await self.db._run_with_retry(_delete)
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error deleting {types} cache rows from "
                f"{self.namespace}: {e}"
            )
            raise
        deleted = int(str(status).rsplit(" ", 1)[-1])
        logger.info(
            f"[{self.workspace}] Deleted {deleted} {types} cache rows from "
            f"{self.namespace}"
        )
        return deleted

    async def drop(self) -> dict[str, str]:
        """Drop the storage"""
        try:
            table_name = namespace_to_table_name(self.namespace)
            if not table_name:
                return {
                    "status": "error",
                    "message": f"Unknown namespace: {self.namespace}",
                }

            drop_sql = SQL_TEMPLATES["drop_specifiy_table_workspace"].format(
                table_name=table_name
            )
            await self.db.execute(drop_sql, {"workspace": self.workspace})
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            return {"status": "error", "message": str(e)}


@dataclass
class _PendingPGVectorDoc:
    """Buffered PG vector upsert awaiting embedding and batched flush.

    ``vector`` is stored as a numpy ndarray (typically float32 from the
    embedding function) once embedded; pgvector's asyncpg codec accepts
    ndarray directly so no per-flush conversion is needed.
    """

    item: dict[str, Any]
    created_at: datetime.datetime
    vector: np.ndarray | None = None


@final
@dataclass
class PGVectorStorage(BaseVectorStorage):
    db: PostgreSQLDB | None = field(default=None)

    def __post_init__(self):
        validate_workspace(self.workspace)
        self._validate_embedding_func()
        self._max_batch_size = self.global_config["embedding_batch_num"]
        # DB-write batching limits (distinct from the embedding batch size above).
        (
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
            self._max_delete_records_per_batch,
        ) = _resolve_pg_batch_limits()
        config = self.global_config.get("vector_db_storage_cls_kwargs", {})
        cosine_threshold = config.get("cosine_better_than_threshold")
        if cosine_threshold is None:
            raise ValueError(
                "cosine_better_than_threshold must be specified in vector_db_storage_cls_kwargs"
            )
        self.cosine_better_than_threshold = cosine_threshold

        # Generate model suffix for table isolation
        self.model_suffix = self._generate_collection_suffix()

        # Get base table name
        base_table = namespace_to_table_name(self.namespace)
        if not base_table:
            raise ValueError(f"Unknown namespace: {self.namespace}")

        # New table name (with suffix)
        # Ensure model_suffix is not empty before appending
        if self.model_suffix:
            self.table_name = f"{base_table}_{self.model_suffix}"
            logger.info(f"PostgreSQL table: {self.table_name}")
        else:
            # Fallback: use base table name if model_suffix is unavailable
            self.table_name = base_table
            logger.warning(
                f"PostgreSQL table: {self.table_name} missing suffix. Pls add model_name to embedding_func for proper workspace data isolation."
            )

        # Legacy table name (without suffix, for migration)
        self.legacy_table_name = base_table

        # Validate table name length (PostgreSQL identifier limit is 63 characters)
        if len(self.table_name) > PG_MAX_IDENTIFIER_LENGTH:
            raise ValueError(
                f"PostgreSQL table name exceeds {PG_MAX_IDENTIFIER_LENGTH} character limit: '{self.table_name}' "
                f"(length: {len(self.table_name)}). "
                f"Consider using a shorter embedding model name or workspace name."
            )

        # Pending buffers: upsert() and delete() queue work here until
        # _flush_pending_vector_ops() runs from index_done_callback() /
        # finalize(). Mirrors OpenSearchVectorDBStorage / NanoVectorDBStorage.
        self._pending_vector_docs: dict[str, _PendingPGVectorDoc] = {}
        self._pending_vector_deletes: set[str] = set()
        # Namespace-keyed lock; created in initialize() after workspace is final.
        self._flush_lock = None

    @staticmethod
    async def _pg_create_table(
        db: PostgreSQLDB, table_name: str, base_table: str, embedding_dim: int
    ) -> None:
        """Create a new vector table by replacing the table name in DDL template,
        and create indexes on id and (workspace, id) columns.

        Args:
            db: PostgreSQLDB instance
            table_name: Name of the new table to create
            base_table: Base table name for DDL template lookup
            embedding_dim: Embedding dimension for vector column
        """
        if base_table not in TABLES:
            raise ValueError(f"No DDL template found for table: {base_table}")

        ddl_template = TABLES[base_table]["ddl"]

        # Determine vector column type based on configuration
        # HALFVEC is used when HNSW_HALFVEC is selected
        vector_type = "VECTOR"
        if getattr(db, "vector_index_type", None) == "HNSW_HALFVEC":
            vector_type = "HALFVEC"

        # Replace embedding dimension placeholder if exists
        ddl = ddl_template.replace(
            "VECTOR(dimension)", f"{vector_type}({embedding_dim})"
        )

        # Replace table name
        ddl = ddl.replace(base_table, table_name)

        # Make creation idempotent to handle restarts and race conditions
        ddl = ddl.replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS ", 1)
        await db.execute(ddl)

        # Create indexes similar to check_tables() but with safe index names
        # Create index for id column
        id_index_name = _safe_index_name(table_name, "id")
        try:
            create_id_index_sql = (
                f"CREATE INDEX IF NOT EXISTS {id_index_name} ON {table_name}(id)"
            )
            logger.info(
                f"PostgreSQL, Creating index {id_index_name} on table {table_name}"
            )
            await db.execute(create_id_index_sql)
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to create index {id_index_name}, Got: {e}"
            )

        # Create composite index for (workspace, id)
        workspace_id_index_name = _safe_index_name(table_name, "workspace_id")
        try:
            create_composite_index_sql = f"CREATE INDEX IF NOT EXISTS {workspace_id_index_name} ON {table_name}(workspace, id)"
            logger.info(
                f"PostgreSQL, Creating composite index {workspace_id_index_name} on table {table_name}"
            )
            await db.execute(create_composite_index_sql)
        except Exception as e:
            logger.error(
                f"PostgreSQL, Failed to create composite index {workspace_id_index_name}, Got: {e}"
            )

    @staticmethod
    async def _ensure_doc_filter_index(
        db: PostgreSQLDB, table_name: str, base_table: str
    ) -> None:
        """Ensure the ``(workspace, full_doc_id)`` btree on a chunk table.

        Without it a ``doc_ids`` search reaches its rows only through the
        vector index's bounded iterative scan, which returns few or none of a
        small selection's rows (docs/design/PgVectorFilteredSearch.md).

        Rules:

        * The build is a plain ``CREATE INDEX`` in one transaction that first
          takes a transaction-scoped advisory lock, all on one connection:
          servers starting together take turns and the later ones find the
          index; a transaction-pooling proxy keeps the transaction on one
          backend; a failed build rolls back and leaves no INVALID index.
        * Never ``CONCURRENTLY`` (it cannot run in a transaction, and two
          concurrent builds deadlock and leave an INVALID index), and never
          through ``db.query`` / ``db.execute`` once the connection is held
          (a pool of one would wait forever).
        * Writes to the table wait for the build: once, at the first start
          after the upgrade. Reads do not.
        * An INVALID index can only come from outside this method; it is
          reported, never dropped. A failure is logged and the filter still
          works, at the lower recall.
        """
        if base_table != "LIGHTRAG_VDB_CHUNKS":
            return
        index_name = _safe_index_name(table_name, "workspace_full_doc_id")
        # Scoped to the table: index names repeat across schemas.
        valid_sql = (
            "SELECT i.indisvalid AS valid FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = $1 AND i.indrelid = to_regclass($2)"
        )
        try:
            row = await db.query(valid_sql, [index_name, table_name])
            if row and row.get("valid"):
                return
            async with db.pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute(_DOC_FILTER_INDEX_LOCK_SQL, index_name)
                    # Re-read under the lock: the last holder may have built it.
                    row = await conn.fetchrow(valid_sql, index_name, table_name)
                    if row and row["valid"]:
                        return
                    if row:
                        logger.warning(
                            f"PostgreSQL, index {index_name} on {table_name} is "
                            f"INVALID (an interrupted CREATE INDEX CONCURRENTLY run "
                            f"outside LightRAG?); left as it is. Run "
                            f"'DROP INDEX {index_name}' and restart to rebuild it"
                        )
                        return
                    logger.info(
                        f"PostgreSQL, Creating index {index_name} on {table_name}; "
                        f"writes to it wait for the build"
                    )
                    await conn.execute(
                        f"CREATE INDEX IF NOT EXISTS {index_name} "
                        f"ON {table_name} (workspace, full_doc_id)"
                    )
        except Exception as e:
            logger.warning(
                f"PostgreSQL, Failed to create index {index_name} on {table_name} "
                f"({type(e).__name__}): {e}; doc_ids searches fall back to the "
                f"vector index and may return fewer rows"
            )

    @staticmethod
    async def _pg_migration_in_progress(
        db: PostgreSQLDB, table_name: str, workspace: str
    ) -> bool:
        """Whether an earlier legacy migration into this workspace was interrupted.

        True means the target may hold only part of the legacy rows and the copy
        must be resumed, however many rows the target already has.
        """
        if not await db.check_table_exists(LEGACY_VECTOR_MIGRATION_STATE_TABLE):
            return False
        row = await db.query(
            f"SELECT TRUE AS in_progress FROM {LEGACY_VECTOR_MIGRATION_STATE_TABLE} "
            "WHERE target_table = $1 AND workspace = $2",
            [table_name.lower(), workspace],
        )
        return bool(row and row.get("in_progress") is True)

    @staticmethod
    async def _pg_migrate_workspace_data(
        db: PostgreSQLDB,
        legacy_table_name: str,
        new_table_name: str,
        workspace: str,
        expected_count: int,
        resume: bool = False,
    ) -> int:
        """Copy one workspace's legacy rows into the new table, in segments.

        Rules for callers:

        - Call it with ``resume=False`` only when the target workspace is
          empty, and with ``resume=True`` only when
          ``_pg_migration_in_progress`` is true. It never overwrites a target
          row (``ON CONFLICT DO NOTHING``), so it is safe to call again after
          any failure, and calling again is the only recovery.
        - The marker row is the fence between server instances: whoever
          clears it ends the migration for everyone. Never copy a legacy row
          outside a statement that holds the marker, and never re-create the
          marker on the resume path -- either one lets a slow instance write
          back rows that a finished instance has since deleted.
        - It raises unless every legacy row of the workspace is present in the
          target afterwards. A raise leaves the in-progress marker behind on
          purpose: the next startup resumes instead of accepting a partial
          target.
        - Each segment is one server-side statement in its own transaction; no
          vector travels through Python. ``expected_count`` is used for
          progress logging only.

        Returns the number of legacy rows scanned. Mechanism, accepted residues
        and rejected alternatives: docs/design/PostgresLegacyVectorMigration.md.
        """
        if not workspace:
            raise ValueError("workspace must be provided")

        state_table = LEGACY_VECTOR_MIGRATION_STATE_TABLE
        marker_key = {"target_table": new_table_name.lower(), "workspace": workspace}

        # Marker BEFORE the first row: from here on a target that holds some
        # rows is known to be unfinished rather than assumed complete. Only a
        # fresh migration writes it, and only while the target is still empty:
        # another instance may have finished the whole migration since the
        # caller looked, and a new marker would reopen it.
        await db.execute(
            f"""CREATE TABLE IF NOT EXISTS {state_table} (
                    target_table VARCHAR(255) NOT NULL,
                    workspace VARCHAR(255) NOT NULL,
                    legacy_table VARCHAR(255) NOT NULL,
                    started_at TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT {state_table}_PK PRIMARY KEY (target_table, workspace)
                    )""",
            ignore_if_exists=True,
        )
        if not resume:
            await db.execute(
                f"INSERT INTO {state_table} (target_table, workspace, legacy_table) "
                "SELECT $1::varchar, $2::varchar, $3::varchar WHERE NOT EXISTS "
                f"(SELECT 1 FROM {new_table_name} WHERE workspace = $2) "
                "ON CONFLICT (target_table, workspace) DO NOTHING",
                {**marker_key, "legacy_table": legacy_table_name.lower()},
            )

        # Name the legacy columns explicitly: the two tables need not share a
        # column order, and a legacy column the target lacks must fail loudly
        # rather than be dropped.
        column_rows = await db.query(
            "SELECT attname FROM pg_attribute "
            "WHERE attrelid = to_regclass($1) AND attnum > 0 AND NOT attisdropped "
            "ORDER BY attnum",
            [legacy_table_name.lower()],
            multirows=True,
        )
        if not column_rows:
            raise DataMigrationError(
                f"PostgreSQL: Could not read the columns of legacy table "
                f"'{legacy_table_name}'"
            )
        columns = ", ".join(
            '"' + row["attname"].replace('"', '""') + '"' for row in column_rows
        )

        # Keyset pagination on the legacy primary key. Every segment takes a
        # share lock on the marker row and copies only while it exists, so the
        # instance that clears the marker waits for segments in flight and no
        # segment starts after it. `guard` and `batch` are each referenced more
        # than once, so PostgreSQL materializes them: the rows inserted and the
        # rows reported are the same set. A retried segment (including one
        # whose COMMIT response was lost) re-reads the same range and conflicts
        # away.
        def _segment_sql(after_first: bool) -> str:
            cursor = "AND id > $3 " if after_first else ""
            limit = "$4" if after_first else "$3"
            return (
                f"WITH guard AS (SELECT 1 FROM {state_table} "
                "WHERE target_table = $2 AND workspace = $1 FOR SHARE), "
                f"batch AS (SELECT {columns} FROM {legacy_table_name} "
                f"WHERE workspace = $1 AND EXISTS (SELECT 1 FROM guard) "
                f"{cursor}ORDER BY id LIMIT {limit}), "
                f"copied AS (INSERT INTO {new_table_name} ({columns}) "
                f"SELECT {columns} FROM batch "
                "ON CONFLICT (workspace, id) DO NOTHING) "
                "SELECT (SELECT COUNT(*) FROM batch) AS batch_rows, "
                "(SELECT MAX(id) FROM batch) AS last_id, "
                "EXISTS (SELECT 1 FROM guard) AS active"
            )

        finished_elsewhere = (
            f"PostgreSQL: Migration of workspace '{workspace}' into "
            f"'{new_table_name}' was completed by another instance"
        )
        target = new_table_name.lower()
        batch_size = LEGACY_VECTOR_MIGRATION_BATCH_SIZE
        scanned = 0
        last_id: str | None = None
        while True:
            if last_id is None:
                segment = await db.query(
                    _segment_sql(False), [workspace, target, batch_size]
                )
            else:
                segment = await db.query(
                    _segment_sql(True), [workspace, target, last_id, batch_size]
                )
            batch_rows = segment.get("batch_rows") if segment else None
            active = segment.get("active") if segment else None
            if (
                not isinstance(batch_rows, int)
                or batch_rows < 0
                or not isinstance(active, bool)
            ):
                raise DataMigrationError(
                    f"PostgreSQL: Unexpected migration segment result: {segment!r}"
                )
            if not active:
                # Not an error and not ours to verify: rows missing from the
                # target now may have been deleted on purpose.
                logger.info(finished_elsewhere)
                return scanned
            if batch_rows == 0:
                break
            scanned += batch_rows
            last_id = segment["last_id"]
            logger.info(
                f"PostgreSQL: {scanned}/{expected_count} records migrated "
                f"for workspace '{workspace}'"
            )
            if batch_rows < batch_size:
                break

        # Verify by identity, not by count: a count would also pass when rows
        # are missing but unrelated rows make up the number. The marker is
        # cleared in the same statement, and only on a clean result, so there
        # is no moment at which a verified target is still marked unfinished
        # or an unverified one is not.
        outcome = await db.query(
            f"WITH missing AS (SELECT COUNT(*) AS n FROM {legacy_table_name} l "
            f"WHERE l.workspace = $1 AND NOT EXISTS (SELECT 1 FROM {new_table_name} n "
            "WHERE n.workspace = l.workspace AND n.id = l.id)), "
            f"cleared AS (DELETE FROM {state_table} WHERE target_table = $2 "
            "AND workspace = $1 AND (SELECT n FROM missing) = 0 RETURNING 1) "
            "SELECT (SELECT n FROM missing) AS missing, "
            "(SELECT COUNT(*) FROM cleared) AS cleared",
            [workspace, target],
        )
        missing = outcome.get("missing") if outcome else None
        cleared = outcome.get("cleared") if outcome else None
        if not isinstance(missing, int) or not isinstance(cleared, int):
            raise DataMigrationError(
                f"PostgreSQL: Unexpected migration verification result: {outcome!r}"
            )
        if cleared == 0:
            if await PGVectorStorage._pg_migration_in_progress(
                db, new_table_name, workspace
            ):
                raise DataMigrationError(
                    "PostgreSQL: Migration verification failed, "
                    f"{missing} legacy records of workspace '{workspace}' are missing "
                    f"from '{new_table_name}'. The migration resumes on the next startup."
                )
            # The marker went before this statement ran (another instance, or
            # this statement retried after a lost COMMIT response).
            logger.info(finished_elsewhere)
        return scanned

    @staticmethod
    async def _check_legacy_vector_dimension(
        db: PostgreSQLDB,
        legacy_table_name: str,
        table_name: str,
        workspace: str,
        embedding_dim: int,
        legacy_count: int,
    ) -> None:
        """Refuse legacy rows whose vectors are in another embedding space.

        Raises ``VectorSpaceMismatchError`` when this workspace's legacy rows
        have a dimension other than ``embedding_dim``; call it before anything
        is created or migrated. A sample with no vector never refuses, and a
        failed probe is a ``DataMigrationError``, never the refusal.
        """
        if legacy_count <= 0:
            return
        legacy_dim = None
        try:
            sample_query = f"SELECT content_vector FROM {legacy_table_name} WHERE workspace = $1 LIMIT 1"
            sample_result = await db.query(sample_query, [workspace])
            # Fix: Use 'is not None' instead of truthiness check to avoid
            # NumPy array boolean ambiguity error
            if sample_result and sample_result.get("content_vector") is not None:
                vector_data = sample_result["content_vector"]
                # pgvector returns list directly, but may also return NumPy arrays
                # when register_vector codec is active on the connection
                if isinstance(vector_data, (list, tuple)):
                    legacy_dim = len(vector_data)
                elif hasattr(vector_data, "__len__") and not isinstance(
                    vector_data, str
                ):
                    # Handle NumPy arrays and other array-like objects
                    legacy_dim = len(vector_data)
                elif hasattr(vector_data, "dimensions") and callable(
                    vector_data.dimensions
                ):
                    # pgvector HalfVector / SparseVector expose dimensions()
                    legacy_dim = vector_data.dimensions()
                elif isinstance(vector_data, str):
                    import json

                    vector_list = json.loads(vector_data)
                    legacy_dim = len(vector_list)

            # Only the STORED side needs a presence check here:
            # `embedding_dim` is non-None by the guard at the top of
            # setup_table, so an undeclared dimension can never
            # reach the typed refusal below.
            if legacy_dim and legacy_dim != embedding_dim:
                logger.error(
                    f"PostgreSQL: Dimension mismatch detected! "
                    f"Legacy table '{legacy_table_name}' has {legacy_dim}d vectors, "
                    f"but new embedding model expects {embedding_dim}d."
                )
                # Typed refusal, not DataMigrationError: nothing is
                # being migrated, and `lightrag-rebuild-vdb` recovers
                # from exactly this condition by dropping the
                # container and rebuilding it from the graph. It can
                # only do that if the refusal is distinguishable from
                # a database outage. See
                # docs/design/VectorSpaceProvenance.md.
                raise VectorSpaceMismatchError(
                    backend="PGVectorStorage",
                    container=legacy_table_name,
                    expected_dim=embedding_dim,
                    stored_dim=legacy_dim,
                    detail=(
                        f"Its {legacy_count} row(s) for workspace "
                        f"'{workspace}' would otherwise be migrated "
                        f"into '{table_name}'."
                    ),
                )

        except (DataMigrationError, VectorSpaceMismatchError):
            # Re-raise as-is to preserve specific error messages --
            # and, for the refusal, its type: reframing it as a
            # migration failure below would hide it from the only
            # tool that can clear it.
            raise
        except Exception as e:
            raise DataMigrationError(
                f"Could not verify legacy table vector dimension: {e}"
            ) from e

    @staticmethod
    async def setup_table(
        db: PostgreSQLDB,
        table_name: str,
        workspace: str,
        embedding_dim: int,
        legacy_table_name: str,
        base_table: str,
    ):
        """
        Setup PostgreSQL table with migration support from legacy tables.

        Ensure final table has workspace isolation index.
        Check vector dimension compatibility before creating the target table or migrating workspace rows into an existing one.
        Drop legacy table if it exists and is empty.
        Migrate data from legacy table to new table when the target table holds no rows for this workspace (or an earlier migration was interrupted).
        This function must be call ClientManager.get_client() to legacy table is migrated to latest schema.

        Args:
            db: PostgreSQLDB instance
            table_name: Name of the new table
            workspace: Workspace to filter records for migration
            legacy_table_name: Name of the legacy table to check for migration
            base_table: Base table name for DDL template lookup
            embedding_dim: Embedding dimension for vector column
        """
        if not workspace:
            raise ValueError("workspace must be provided")

        if embedding_dim is None:
            # A dimension nobody declared is not an embedding-space change.
            # `legacy_dim != None` in the compatibility check below would
            # otherwise raise the typed refusal, and `lightrag-rebuild-vdb`
            # answers that by DROPPING the container: this workspace's legacy
            # rows would be deleted over a fact nobody reported, and the
            # follow-up initialize() would then die on `VECTOR(None)` DDL, so
            # the rebuild never happens either. Raised here rather than at the
            # comparison because that check sits inside a `try` whose
            # `except Exception` reframes everything it catches as
            # DataMigrationError; out here it stays a plain, non-droppable
            # schema error on every path through this function. See "Absent
            # evidence never refuses" in docs/design/VectorSpaceProvenance.md.
            raise ValueError(
                f"embedding_dim must be provided to create or migrate "
                f"'{table_name}': the configured embedding function declares none."
            )
        # Before any table is created or migrated, for the same reason as the
        # guard above: a configuration error must not leave a half-built table.
        _check_vector_index_dimension(
            getattr(db, "vector_index_type", None), embedding_dim
        )

        if getattr(db, "auto_migrate", True) is False:
            from .postgres_schema import validate_vector_table

            await validate_vector_table(
                db, table_name, base_table, workspace, embedding_dim, legacy_table_name
            )
            return

        new_table_exists = await db.check_table_exists(table_name)
        legacy_exists = legacy_table_name and await db.check_table_exists(
            legacy_table_name
        )

        # Case 1: Only new table exists or new table is the same as legacy table
        #         No data migration needed, ensuring index is created then return
        if (new_table_exists and not legacy_exists) or (
            new_table_exists and (table_name.lower() == legacy_table_name.lower())
        ):
            await db._create_vector_index(table_name, embedding_dim)
            await PGVectorStorage._ensure_doc_filter_index(db, table_name, base_table)

            workspace_count_query = (
                f"SELECT COUNT(*) as count FROM {table_name} WHERE workspace = $1"
            )
            workspace_count_result = await db.query(workspace_count_query, [workspace])
            workspace_count = (
                workspace_count_result.get("count", 0) if workspace_count_result else 0
            )
            if workspace_count == 0 and not (
                table_name.lower() == legacy_table_name.lower()
            ):
                logger.warning(
                    f"PostgreSQL: workspace data in table '{table_name}' is empty. "
                    f"Ensure it is caused by new workspace setup and not an unexpected embedding model change."
                )

            return

        legacy_count = None
        if not new_table_exists:
            # Check vector dimension compatibility before creating new table
            if legacy_exists:
                count_query = f"SELECT COUNT(*) as count FROM {legacy_table_name} WHERE workspace = $1"
                count_result = await db.query(count_query, [workspace])
                legacy_count = count_result.get("count", 0) if count_result else 0

                await PGVectorStorage._check_legacy_vector_dimension(
                    db,
                    legacy_table_name,
                    table_name,
                    workspace,
                    embedding_dim,
                    legacy_count,
                )

            await PGVectorStorage._pg_create_table(
                db, table_name, base_table, embedding_dim
            )
            logger.info(f"PostgreSQL: New table '{table_name}' created successfully")

            if not legacy_exists:
                await db._create_vector_index(table_name, embedding_dim)
                await PGVectorStorage._ensure_doc_filter_index(
                    db, table_name, base_table
                )
                logger.info(
                    "Ensure this new table creation is caused by new workspace setup and not an unexpected embedding model change."
                )
                return

        # Ensure vector index is created
        await db._create_vector_index(table_name, embedding_dim)
        await PGVectorStorage._ensure_doc_filter_index(db, table_name, base_table)

        # Case 2: Legacy table exist
        if legacy_exists:
            workspace_info = f" for workspace '{workspace}'"

            # Only drop legacy table if entire table is empty
            total_count_query = f"SELECT COUNT(*) as count FROM {legacy_table_name}"
            total_count_result = await db.query(total_count_query, [])
            total_count = (
                total_count_result.get("count", 0) if total_count_result else 0
            )
            if total_count == 0:
                logger.info(
                    f"PostgreSQL: Empty legacy table '{legacy_table_name}' deleted successfully"
                )
                drop_query = f"DROP TABLE {legacy_table_name}"
                await db.execute(drop_query, None)
                return

            # No data migration needed if legacy workspace is empty
            if legacy_count is None:
                count_query = f"SELECT COUNT(*) as count FROM {legacy_table_name} WHERE workspace = $1"
                count_result = await db.query(count_query, [workspace])
                legacy_count = count_result.get("count", 0) if count_result else 0

            if legacy_count == 0:
                logger.info(
                    f"PostgreSQL: No records{workspace_info} found in legacy table. "
                    f"No data migration needed."
                )
                return

            new_count_query = (
                f"SELECT COUNT(*) as count FROM {table_name} WHERE workspace = $1"
            )
            new_count_result = await db.query(new_count_query, [workspace])
            new_table_workspace_count = (
                new_count_result.get("count", 0) if new_count_result else 0
            )

            # An interrupted migration outranks the row count: its target is
            # non-empty AND incomplete, which a count alone cannot tell apart
            # from a finished one.
            resuming = await PGVectorStorage._pg_migration_in_progress(
                db, table_name, workspace
            )

            if new_table_workspace_count > 0 and not resuming:
                logger.warning(
                    f"PostgreSQL: Both new and legacy collection have data. "
                    f"{legacy_count} records in {legacy_table_name} require manual deletion after migration verification."
                )
                if new_table_workspace_count < legacy_count:
                    # Not proof of anything -- deletions after a completed
                    # migration look the same -- but it is the only trace a
                    # migration interrupted under an older version leaves.
                    logger.warning(
                        f"PostgreSQL: '{table_name}' holds {new_table_workspace_count} "
                        f"records{workspace_info}, fewer than the {legacy_count} in "
                        f"'{legacy_table_name}'. If documents were not deleted since "
                        "the migration, it may have been interrupted under an older "
                        "version; see docs/design/PostgresLegacyVectorMigration.md."
                    )
                return

            # A target table that already existed was never dimension-checked
            # above, but Case 3 below migrates legacy rows into it all the same.
            # Refuse only here, after the empty-legacy and already-migrated
            # returns, which migrate nothing.
            if new_table_exists:
                await PGVectorStorage._check_legacy_vector_dimension(
                    db,
                    legacy_table_name,
                    table_name,
                    workspace,
                    embedding_dim,
                    legacy_count,
                )

            # Case 3: Legacy has workspace data and the new table is empty for
            #         the workspace, or an earlier migration was interrupted
            logger.info(
                f"PostgreSQL: Found legacy table '{legacy_table_name}' with {legacy_count} records{workspace_info}."
            )
            if resuming:
                logger.warning(
                    f"PostgreSQL: Resuming interrupted migration from '{legacy_table_name}' "
                    f"to '{table_name}'{workspace_info}; {new_table_workspace_count} "
                    "records are already in place."
                )
            else:
                logger.info(
                    f"PostgreSQL: Migrating data from legacy table '{legacy_table_name}' to new table '{table_name}'"
                )

            try:
                await PGVectorStorage._pg_migrate_workspace_data(
                    db,
                    legacy_table_name,
                    table_name,
                    workspace,
                    legacy_count,
                    resume=resuming,
                )

            except DataMigrationError:
                # Re-raise DataMigrationError as-is to preserve specific error messages
                raise
            except Exception as e:
                logger.error(
                    f"PostgreSQL: Failed to migrate data from legacy table '{legacy_table_name}' to new table '{table_name}': {e}"
                )
                raise DataMigrationError(
                    f"Failed to migrate data from legacy table '{legacy_table_name}' to new table '{table_name}'"
                ) from e

            logger.info(
                f"PostgreSQL: Migration from '{legacy_table_name}' to '{table_name}' completed successfully"
            )
            logger.warning(
                "PostgreSQL: Manual deletion is required after data migration verification."
            )

    async def initialize(self):
        async with get_data_init_lock():
            if self.db is None:
                # Declare this class's OWN requirement rather than asking
                # global_config what the vector backend is. This storage IS the
                # pgvector backend, so it always needs the extension and the
                # asyncpg codec — even when constructed directly with a
                # global_config that never named a vector backend. Reading the
                # ambient value would resolve to None there and, since an
                # unspecified backend no longer implies pgvector (see get_config),
                # hand back a pool with no vector codec that only fails later.
                #
                # In every LightRAG-driven path the two are identical: this class
                # is only instantiated because global_config["vector_storage"] is
                # "PGVectorStorage". A caller that hand-builds this storage
                # alongside another PG storage under a bare global_config now gets
                # an explicit signature-mismatch RuntimeError instead, which is the
                # correct answer for a config that never said it wanted pgvector.
                self.db = await ClientManager.get_client(
                    vector_storage="PGVectorStorage"
                )

            # Implement workspace priority: PostgreSQLDB.workspace > self.workspace > "default"
            if self.db.workspace:
                # Use PostgreSQLDB's workspace (highest priority)
                logger.info(
                    f"Using PG_WORKSPACE environment variable: '{self.db.workspace}' (overriding '{self.workspace}/{self.namespace}')"
                )
                self.workspace = self.db.workspace
            elif hasattr(self, "workspace") and self.workspace:
                # Use storage class's workspace (medium priority)
                pass
            else:
                # Use "default" for compatibility (lowest priority)
                self.workspace = "default"

            # Taken here, before anything that can refuse. setup_table() raises
            # VectorSpaceMismatchError when the legacy table holds another
            # embedding space, and a refused storage MUST still be able to serve
            # drop(), which is how `lightrag-rebuild-vdb` clears that refusal.
            # Assigning the lock after setup_table left it at None on the
            # refusal path, so drop() then died on `async with None`. The
            # workspace is final by this point, which is why this cannot move
            # any earlier. See docs/design/VectorSpaceProvenance.md.
            if self._flush_lock is None:
                self._flush_lock = get_namespace_lock(
                    self.namespace, workspace=self.workspace
                )

            # Setup table (create if not exists and handle migration)
            await PGVectorStorage.setup_table(
                self.db,
                self.table_name,
                self.workspace,  # CRITICAL: Filter migration by workspace
                embedding_dim=self.embedding_func.embedding_dim,
                legacy_table_name=self.legacy_table_name,
                base_table=self.legacy_table_name,  # base_table for DDL template lookup
            )

    async def finalize(self):
        """Flush pending vector ops then release the shared PG client.

        Captures regular ``Exception`` from the flush so it can be re-raised
        as a ``RuntimeError`` naming the unflushed buffer counts after the
        client is released. ``BaseException`` (``CancelledError``,
        ``KeyboardInterrupt``, ``SystemExit``) is intentionally NOT caught
        so it can propagate through ``finally`` — the buffer-count reframing
        below is skipped in that case (the propagating exception already
        signals shutdown; conflating it with "left N pending" would be
        misleading).

        Idempotency:
            Re-entry after a successful or failed first call is a no-op for
            the flush (client is already released), but still raises if
            buffers remain non-empty so the operator sees the data-loss
            signal again.
        """
        if self.db is None:
            pending_docs = len(self._pending_vector_docs)
            pending_deletes = len(self._pending_vector_deletes)
            if pending_docs or pending_deletes:
                raise RuntimeError(
                    f"[{self.workspace}] PGVectorStorage.finalize() re-entry: "
                    f"client already released; {pending_docs} pending upserts "
                    f"and {pending_deletes} pending deletes cannot be flushed"
                )
            return

        flush_error: Exception | None = None
        try:
            try:
                await self._flush_pending_vector_ops()
            except Exception as e:
                flush_error = e
        finally:
            if self.db is not None:
                await ClientManager.release_client(self.db)
                self.db = None

        pending_docs = len(self._pending_vector_docs)
        pending_deletes = len(self._pending_vector_deletes)
        if flush_error is not None:
            raise RuntimeError(
                f"[{self.workspace}] PGVectorStorage.finalize() flush raised; "
                f"{pending_docs} pending upserts and {pending_deletes} pending "
                f"deletes were left buffered (client released, data lost)"
            ) from flush_error
        if pending_docs or pending_deletes:
            raise RuntimeError(
                f"[{self.workspace}] PGVectorStorage.finalize() left "
                f"{pending_docs} pending upserts and {pending_deletes} "
                f"pending deletes buffered after final flush attempt"
            )

    def _upsert_chunks(
        self, item: dict[str, Any], current_time: datetime.datetime
    ) -> tuple[str, tuple[Any, ...]]:
        """Prepare upsert data for chunks.

        Returns:
            Tuple of (SQL template, values tuple for executemany)
        """
        try:
            upsert_sql = SQL_TEMPLATES["upsert_chunk"].format(
                table_name=self.table_name
            )
            # Return tuple in the exact order of SQL parameters ($1, $2, ...)
            values: tuple[Any, ...] = (
                self.workspace,  # $1
                item["__id__"],  # $2
                item["tokens"],  # $3
                item["chunk_order_index"],  # $4
                item["full_doc_id"],  # $5
                item["content"],  # $6
                item["__vector__"],  # $7 - numpy array, handled by pgvector codec
                item["file_path"],  # $8
                current_time,  # $9
                current_time,  # $10
            )
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error to prepare upsert,\nerror: {e}\nitem: {item}"
            )
            raise

        return upsert_sql, values

    def _upsert_entities(
        self, item: dict[str, Any], current_time: datetime.datetime
    ) -> tuple[str, tuple[Any, ...]]:
        """Prepare upsert data for entities.

        Returns:
            Tuple of (SQL template, values tuple for executemany)
        """
        upsert_sql = SQL_TEMPLATES["upsert_entity"].format(table_name=self.table_name)
        source_id = item["source_id"]
        if isinstance(source_id, str) and "<SEP>" in source_id:
            chunk_ids = source_id.split("<SEP>")
        else:
            chunk_ids = [source_id]

        # Return tuple in the exact order of SQL parameters ($1, $2, ...)
        values: tuple[Any, ...] = (
            self.workspace,  # $1
            item["__id__"],  # $2
            item["entity_name"],  # $3
            item["content"],  # $4
            item["__vector__"],  # $5 - numpy array, handled by pgvector codec
            chunk_ids,  # $6
            item.get("file_path", None),  # $7
            current_time,  # $8
            current_time,  # $9
        )
        return upsert_sql, values

    def _upsert_relationships(
        self, item: dict[str, Any], current_time: datetime.datetime
    ) -> tuple[str, tuple[Any, ...]]:
        """Prepare upsert data for relationships.

        Returns:
            Tuple of (SQL template, values tuple for executemany)
        """
        upsert_sql = SQL_TEMPLATES["upsert_relationship"].format(
            table_name=self.table_name
        )
        source_id = item["source_id"]
        if isinstance(source_id, str) and "<SEP>" in source_id:
            chunk_ids = source_id.split("<SEP>")
        else:
            chunk_ids = [source_id]

        # Return tuple in the exact order of SQL parameters ($1, $2, ...)
        values: tuple[Any, ...] = (
            self.workspace,  # $1
            item["__id__"],  # $2
            item["src_id"],  # $3
            item["tgt_id"],  # $4
            item["content"],  # $5
            item["__vector__"],  # $6 - numpy array, handled by pgvector codec
            chunk_ids,  # $7
            item.get("file_path", None),  # $8
            current_time,  # $9
            current_time,  # $10
        )
        return upsert_sql, values

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Buffer vector docs for embedding and batched flush.

        Correctness premise:
            LightRAG's pipeline is the normal write path for graph/vector
            mutations and guarantees a single writer process per workspace.
            This storage follows the same deferred-embedding contract as
            OpenSearchVectorDBStorage: the pending buffer is process-local.
            Committed PG rows are immediately visible across workers, but
            *buffered* writes are not — readers in other workers will not
            see them until the writing worker calls index_done_callback().

            Non-pipeline writers must provide equivalent single-writer
            serialization and must flush explicitly before depending on
            reads from another worker.

        Memory expectation:
            Pending docs (raw ``content`` strings, plus cached float32
            vectors once embedded) accumulate in process memory until the
            next ``index_done_callback()`` / ``finalize()``. This matches
            the OpenSearch/Nano/Faiss contract. Callers performing very
            large ingests should flush periodically (every N upserts) to
            cap working-set size.
        """
        if not data:
            return

        logger.debug(
            f"[{self.workspace}] Buffering {len(data)} vectors for {self.namespace}"
        )

        # Build pending docs outside the lock; UTC naive datetime mirrors
        # the previous direct-write code path (the _upsert_* helpers feed
        # this straight into asyncpg as a timestamp).
        current_time = datetime.datetime.now(timezone.utc).replace(tzinfo=None)
        pending_docs: list[tuple[str, _PendingPGVectorDoc]] = []
        for i, (k, v) in enumerate(data.items(), start=1):
            pending_docs.append(
                (
                    k,
                    _PendingPGVectorDoc(
                        item={"__id__": k, **v},
                        created_at=current_time,
                    ),
                )
            )
            await _cooperative_yield(i)

        async with self._flush_lock:
            for doc_id, pending_doc in pending_docs:
                # Invariant: a later upsert wins over an earlier delete; the
                # unconditional dict assignment also discards any cached
                # stale vector from a prior upsert of the same id.
                self._pending_vector_deletes.discard(doc_id)
                self._pending_vector_docs[doc_id] = pending_doc

    async def _flush_pending_vector_ops(self) -> None:
        """Flush buffered PG vector upserts and deletes in one transaction.

        Concurrency:
            All buffer reads/writes and destructive server mutations on
            this storage run under ``self._flush_lock``. Embedding stays
            inside that lock so a destructive operation cannot interleave
            between embedding and the PG write in the same process.

        Failure handling:
            PG cannot expose per-document statuses, so flush is
            all-or-nothing:
              * If embedding fails the buffers stay intact (next flush
                retries; cached vectors are reused).
              * If ``_run_with_retry`` raises the transaction rolls back
                and the buffers stay intact. Cached vectors stay attached
                to pending docs so the next flush does not re-embed.
              * On success both buffers are cleared.

        Post-finalize / pre-initialize:
            Calling this after ``finalize()`` (``self.db is None``) or
            before ``initialize()`` (``self._flush_lock is None``) with a
            non-empty buffer raises ``RuntimeError`` — silently dropping
            buffered writes would defeat the data-loss visibility that
            ``finalize()`` provides. An empty-buffer call is a no-op.
        """
        if self._flush_lock is None:
            pending_docs = len(self._pending_vector_docs)
            pending_deletes = len(self._pending_vector_deletes)
            if pending_docs or pending_deletes:
                raise RuntimeError(
                    f"[{self.workspace}] PGVectorStorage._flush_pending_vector_ops "
                    f"called before initialize(); {pending_docs} pending upserts "
                    f"and {pending_deletes} pending deletes cannot be flushed"
                )
            return

        async with self._flush_lock:
            if not self._pending_vector_docs and not self._pending_vector_deletes:
                return
            if self.db is None:
                pending_docs = len(self._pending_vector_docs)
                pending_deletes = len(self._pending_vector_deletes)
                raise RuntimeError(
                    f"[{self.workspace}] PGVectorStorage._flush_pending_vector_ops "
                    f"called after client release; {pending_docs} pending upserts "
                    f"and {pending_deletes} pending deletes cannot be flushed"
                )

            timing_label = f"{self.workspace} PGVectorStorage.flush[{self.namespace}]"
            total_start = time.perf_counter()
            performance_timing_log(
                "[%s] start upserts=%s deletes=%s max_batch_size=%s",
                timing_label,
                len(self._pending_vector_docs),
                len(self._pending_vector_deletes),
                self._max_batch_size,
            )

            # --- Embedding phase ---------------------------------------------
            docs_to_embed = [
                (doc_id, pending_doc)
                for doc_id, pending_doc in self._pending_vector_docs.items()
                if pending_doc.vector is None
            ]
            if docs_to_embed:

                def _store(batch, vectors) -> None:
                    for (_, pending_doc), embedding in zip(batch, vectors):
                        pending_doc.vector = embedding

                embedding_start = time.perf_counter()
                await self._embed_pending_batches(
                    docs_to_embed,
                    [pending_doc.item["content"] for _, pending_doc in docs_to_embed],
                    _store,
                )
                performance_timing_log(
                    "[%s] embedding completed in %.4fs docs=%s",
                    timing_label,
                    time.perf_counter() - embedding_start,
                    len(docs_to_embed),
                )

            # --- Build batch tuples ------------------------------------------
            if is_namespace(self.namespace, NameSpace.VECTOR_STORE_CHUNKS):
                build_tuple = self._upsert_chunks
            elif is_namespace(self.namespace, NameSpace.VECTOR_STORE_ENTITIES):
                build_tuple = self._upsert_entities
            elif is_namespace(self.namespace, NameSpace.VECTOR_STORE_RELATIONSHIPS):
                build_tuple = self._upsert_relationships
            else:
                raise ValueError(f"{self.namespace} is not supported")

            batch_values: list[tuple[Any, ...]] = []
            upsert_sql: str | None = None
            for i, (doc_id, pending_doc) in enumerate(
                self._pending_vector_docs.items(), start=1
            ):
                if pending_doc.vector is None:
                    # Should not happen: every pending doc was embedded above
                    # or had a cached vector from a previous lazy embed.
                    raise RuntimeError(
                        f"[{self.workspace}] Pending vector for id={doc_id} "
                        f"missing after embedding phase"
                    )
                # Coerce to float32 ndarray if not already (defensive; the
                # embedding func typically returns float32 but a custom
                # provider may return float64 — pgvector wants float32).
                item = dict(pending_doc.item)
                vector = pending_doc.vector
                if not isinstance(vector, np.ndarray) or vector.dtype != np.float32:
                    vector = np.asarray(vector, dtype=np.float32)
                item["__vector__"] = vector
                upsert_sql, values = build_tuple(item, pending_doc.created_at)
                batch_values.append(values)
                await _cooperative_yield(i)

            pending_delete_ids = list(self._pending_vector_deletes)

            # --- Persistence -------------------------------------------------
            # upsert and delete run as separate, payload/record-bounded phases
            # (mirrors mongo_impl). The two buffers are disjoint -- upsert()
            # discards from pending_deletes and delete() pops from pending_docs
            # -- so phase ordering is irrelevant. Each chunk is its own
            # transaction; both ops are idempotent (ON CONFLICT / ANY($2)), so a
            # mid-flush failure raises with the buffers intact and the next
            # flush replays everything (fail-fast-retain). This trades the old
            # single-transaction atomicity for bounded peak memory / tx duration.
            log_prefix = f"[{self.workspace}] {self.namespace} flush:"

            upsert_batches = (
                _chunk_by_budget(
                    batch_values,
                    _estimate_record_bytes,
                    self._max_upsert_payload_bytes,
                    self._max_upsert_records_per_batch,
                )
                if batch_values and upsert_sql
                else []
            )
            if len(upsert_batches) > 1:
                logger.info(
                    f"{log_prefix} upsert split into {len(upsert_batches)} batches "
                    f"for {len(batch_values)} records "
                    f"(max_payload={self._max_upsert_payload_bytes} batch={self._max_upsert_records_per_batch})"
                )

            # ``or 1`` guards an upsert-only flush: with the delete cap disabled
            # (<= 0) and no pending deletes, the fallback would be 0 and the
            # range() step below would raise even though there is nothing to
            # delete. The empty-list loop then simply no-ops.
            delete_batch_size = (
                self._max_delete_records_per_batch
                if self._max_delete_records_per_batch > 0
                else len(pending_delete_ids) or 1
            )
            if pending_delete_ids and len(pending_delete_ids) > delete_batch_size:
                logger.info(
                    f"{log_prefix} delete {len(pending_delete_ids)} ids split "
                    f"into batches (batch_size={delete_batch_size})"
                )
            delete_sql = (
                f"DELETE FROM {self.table_name} WHERE workspace=$1 AND id = ANY($2)"
            )

            try:
                for batch_index, (sub_batch, estimated_bytes) in enumerate(
                    upsert_batches, start=1
                ):
                    if (
                        len(sub_batch) == 1
                        and self._max_upsert_payload_bytes > 0
                        and estimated_bytes > self._max_upsert_payload_bytes
                    ):
                        logger.warning(
                            f"{log_prefix} single record id={sub_batch[0][1]} "
                            f"estimated {estimated_bytes} bytes exceeds {self._max_upsert_payload_bytes}"
                        )

                    async def _flush_upsert(
                        connection: asyncpg.Connection,
                        _sql: str = upsert_sql,
                        _data: list[tuple] = sub_batch,
                        _batch_index: int = batch_index,
                        _num_batches: int = len(upsert_batches),
                    ) -> None:
                        async with connection.transaction():
                            execute_start = time.perf_counter()
                            await connection.executemany(_sql, _data)
                            performance_timing_log(
                                "[%s] sub-batch %s/%s executemany completed in %.4fs batch_size=%s",
                                timing_label,
                                _batch_index,
                                _num_batches,
                                time.perf_counter() - execute_start,
                                len(_data),
                            )

                    await self.db._run_with_retry(
                        _flush_upsert, timing_label=timing_label
                    )

                for i in range(0, len(pending_delete_ids), delete_batch_size):
                    id_slice = pending_delete_ids[i : i + delete_batch_size]

                    async def _flush_delete(
                        connection: asyncpg.Connection,
                        _ids: list[str] = id_slice,
                    ) -> None:
                        async with connection.transaction():
                            await connection.execute(delete_sql, self.workspace, _ids)

                    await self.db._run_with_retry(
                        _flush_delete, timing_label=timing_label
                    )
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error flushing vector ops "
                    f"(upserts={len(batch_values)}, "
                    f"deletes={len(pending_delete_ids)}): {e}"
                )
                raise

            # Success: clear committed buffers. Cached vectors live on
            # those records and are GC'd with them.
            self._pending_vector_docs.clear()
            self._pending_vector_deletes.clear()
            performance_timing_log(
                "[%s] total complete in %.4fs upserts=%s deletes=%s",
                timing_label,
                time.perf_counter() - total_start,
                len(batch_values),
                len(pending_delete_ids),
            )

    #################### query method ###############
    def doc_filter_unavailable(self) -> str | None:
        return self._chunk_doc_filter_unavailable()

    async def query(
        self,
        query: str,
        top_k: int,
        query_embedding: list[float] = None,
        *,
        doc_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Similarity search; ``doc_ids`` filters the chunk table by
        ``full_doc_id``, served by the btree ``setup_table`` ensures (see
        docs/design/PgVectorFilteredSearch.md)."""
        allowed = self._doc_filter_ids(doc_ids)
        if allowed is not None and not allowed:
            return []
        if query_embedding is not None:
            embedding = query_embedding
        else:
            embeddings = await self.embedding_func(
                [query], context="query", _priority=DEFAULT_QUERY_PRIORITY
            )  # higher priority for query
            embedding = embeddings[0]

        # Use positional $4 parameter instead of string-interpolated literal.
        # asyncpg sends the embedding via register_vector binary codec, avoiding
        # per-query text serialization and PostgreSQL text-to-vector parsing.
        vector_cast = (
            "halfvec"
            if getattr(self.db, "vector_index_type", None) == "HNSW_HALFVEC"
            else "vector"
        )
        sql = SQL_TEMPLATES[self.namespace].format(
            table_name=self.table_name,
            vector_cast=vector_cast,
            doc_filter=(
                ""
                if allowed is None
                else "\n                AND full_doc_id = ANY($5::varchar[])"
            ),
        )
        # IVFFLAT iterative scan is relaxed_order only: restore distance order.
        resort = (
            getattr(self.db, "vector_index_type", None) == "IVFFLAT"
            and getattr(self.db, "iterative_scan_supported", None) is not False
        )
        if resort:
            sql = _with_distance_resort(sql, vector_cast)
        params = {
            "workspace": self.workspace,
            "closer_than_threshold": 1 - self.cosine_better_than_threshold,
            "top_k": top_k,
            "embedding": embedding,
        }
        if allowed is not None:
            params["doc_ids"] = allowed
        results = await self.db.query(
            sql,
            params=list(params.values()),
            multirows=True,
            iterative_scan=True,
            ann_top_k=top_k,
        )
        if resort and results:
            for row in results:
                row.pop(_DISTANCE_COLUMN, None)
        return results

    async def index_done_callback(self) -> None:
        await self._flush_pending_vector_ops()

    async def drop_pending_index_ops(self) -> None:
        """Discard buffered upserts/deletes (pipeline aborting on error)."""
        async with self._flush_lock:
            self._pending_vector_docs.clear()
            self._pending_vector_deletes.clear()

    async def delete(self, ids: list[str]) -> None:
        """Buffer vector deletes for batched flush.

        A delete cancels any pending upsert for the same id. The actual PG
        delete is performed by ``_flush_pending_vector_ops`` during the next
        ``index_done_callback`` / ``finalize`` call.
        """
        if not ids:
            return
        if isinstance(ids, set):
            ids = list(ids)
        async with self._flush_lock:
            for doc_id in ids:
                self._pending_vector_docs.pop(doc_id, None)
                self._pending_vector_deletes.add(doc_id)
        logger.debug(
            f"[{self.workspace}] Buffered delete for {len(ids)} vectors in {self.namespace}"
        )

    async def delete_entity(self, entity_name: str) -> None:
        """Delete an entity vector by entity name.

        Runs the SQL predicate delete (``WHERE entity_name=$2``) immediately
        under ``_flush_lock`` so it cannot interleave with a flush of the
        same namespace, and — only after the SQL succeeds — prunes the
        matching pending docs and any pending delete that would otherwise
        re-fire. If the SQL raises, the buffer is left untouched so a
        subsequent retry can still observe the pending state instead of
        silently losing it, and the exception is logged and re-raised so
        the caller (e.g. ``adelete_by_entity``) short-circuits before
        ``_persist_graph_updates()`` flushes those preserved pending
        upserts back into the table. Matches the cross-backend contract
        documented on the Qdrant / Milvus / Mongo implementations: "server-
        side failures are re-raised; the caller decides whether to retry."

        The SQL predicate is kept (rather than ``self.delete([ent_id])``) as
        a safety net for legacy rows whose ``id`` may not equal
        ``compute_mdhash_id(entity_name, prefix="ent-")``.

        Raises:
            RuntimeError: if called before ``initialize()`` (``_flush_lock``
                is still ``None``). Silently dropping a destructive intent
                would defeat the data-loss visibility that the rest of this
                storage enforces; the caller must initialize first.
        """
        if self._flush_lock is None:
            raise RuntimeError(
                f"[{self.workspace}] PGVectorStorage.delete_entity called before "
                f"initialize(); call initialize_storages() on the LightRAG instance "
                f"before issuing destructive operations"
            )
        entity_id = compute_mdhash_id(entity_name, prefix="ent-")

        def _prune_pending() -> None:
            # Drop any pending upsert keyed by hash id or matching
            # entity_name in the buffered payload (relationship docs
            # have no entity_name; the lookup is a harmless no-op).
            self._pending_vector_docs.pop(entity_id, None)
            for buffered_id in [
                k
                for k, v in self._pending_vector_docs.items()
                if v.item.get("entity_name") == entity_name
            ]:
                self._pending_vector_docs.pop(buffered_id, None)
            # Drop any redundant pending delete; the SQL above covered it.
            self._pending_vector_deletes.discard(entity_id)

        try:
            async with self._flush_lock:
                if self.db is None:
                    # Storage already finalized; buffer is the only state
                    # left, so apply the delete intent there.
                    _prune_pending()
                    return
                delete_sql = (
                    f"DELETE FROM {self.table_name} "
                    "WHERE workspace=$1 AND entity_name=$2"
                )
                await self.db.execute(
                    delete_sql,
                    {"workspace": self.workspace, "entity_name": entity_name},
                )
                # SQL succeeded — safe to prune buffer. If it had raised,
                # we'd skip this so the pending state remains for retry.
                _prune_pending()
            logger.debug(
                f"[{self.workspace}] Successfully deleted entity {entity_name}"
            )
        except Exception as e:
            # Re-raise so the caller can short-circuit and skip the
            # subsequent flush; otherwise the pending upsert we just
            # preserved would be persisted back, undoing the delete.
            logger.error(f"[{self.workspace}] Error deleting entity {entity_name}: {e}")
            raise

    async def delete_entity_relation(self, entity_name: str) -> None:
        """Delete all relation vectors where ``entity_name`` is src or tgt.

        Predicate-based; runs immediately. The whole method holds
        ``_flush_lock`` so it cannot interleave with a flush of buffered
        relation upserts.

        Buffer semantics — post-prune with caller short-circuit contract:
            Any pending relation upsert whose ``src_id`` or ``tgt_id``
            matches ``entity_name`` is pruned from ``_pending_vector_docs``
            **only after** the SQL predicate delete succeeds. On SQL
            failure the pending docs are left intact and the exception is
            re-raised. This avoids silently dropping buffered relation
            vectors that the user never told us to discard.

            Correctness relies on the caller short-circuiting before it
            can trigger ``index_done_callback`` and flush those preserved
            pending upserts back into the table (which would undo the
            delete intent on a partial server-side delete). The single
            in-tree caller ``adelete_by_entity`` in ``utils_graph.py``
            honors this: its ``except`` clause skips both ``delete_node``
            and ``_persist_graph_updates``, so on failure both the graph
            and the pending vector buffer stay consistent with the
            "delete never happened" state and the operation converges on
            the next retry. Callers that need to rename or re-link the
            entity must re-issue the relation upserts after a successful
            call.

        Raises:
            RuntimeError: if called before ``initialize()`` (``_flush_lock``
                is still ``None``). Silently dropping a destructive intent
                would defeat the data-loss visibility that the rest of this
                storage enforces; the caller must initialize first.
        """
        if self._flush_lock is None:
            raise RuntimeError(
                f"[{self.workspace}] PGVectorStorage.delete_entity_relation called "
                f"before initialize(); call initialize_storages() on the LightRAG "
                f"instance before issuing destructive operations"
            )

        def _prune_pending() -> None:
            for buffered_id in [
                k
                for k, v in self._pending_vector_docs.items()
                if v.item.get("src_id") == entity_name
                or v.item.get("tgt_id") == entity_name
            ]:
                self._pending_vector_docs.pop(buffered_id, None)

        try:
            async with self._flush_lock:
                if self.db is None:
                    # Storage already finalized; buffer is the only state
                    # left, so apply the delete intent there.
                    _prune_pending()
                    return
                delete_sql = (
                    f"DELETE FROM {self.table_name} "
                    "WHERE workspace=$1 AND (source_id=$2 OR target_id=$2)"
                )
                await self.db.execute(
                    delete_sql,
                    {"workspace": self.workspace, "entity_name": entity_name},
                )
                # SQL succeeded — safe to prune pending relation docs. If
                # it had raised, we'd skip this so the pending state
                # remains for retry on the next call.
                _prune_pending()
            logger.debug(
                f"[{self.workspace}] Successfully deleted relations for entity {entity_name}"
            )
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error deleting relations for entity {entity_name}: {e}"
            )
            raise

    async def is_empty(self) -> bool:
        """Whether this container holds no vectors. See ``BaseVectorStorage``.

        **No ``except`` here, on purpose.** Every other read on this class
        catches its transport errors and answers with a miss, which is why the
        startup gate could not use them: an outage and an empty container
        arrive as the same value. This method is the one that must tell them
        apart, so a failed read propagates and the gate treats it as "no
        evidence" rather than as emptiness.

        A pending upsert counts as non-empty; ``_pending_vector_deletes`` is
        not subtracted, because ``True`` is the only answer here that can
        refuse a deployment.

        Scoped by ``workspace``, not just by table: PostgreSQL isolates
        workspaces with a column, so an unfiltered read would report a sibling
        workspace's rows as this one's. The table name already carries the
        embedding model and dimension, which is exactly why this backend needs
        the check -- a model change lands in a different, empty table.
        """
        async with self._flush_lock:
            if self._pending_vector_docs:
                return False

        query = (
            f"SELECT EXISTS(SELECT 1 FROM {self.table_name} WHERE workspace=$1) "
            f"AS has_data"
        )
        result = await self.db.query(query, [self.workspace])
        if not result or "has_data" not in result:
            # `SELECT EXISTS(...)` always produces exactly one row, so no row
            # means the read did not do what it claims. Raising keeps that out
            # of the "empty" answer, which is the only one that can refuse.
            raise RuntimeError(
                f"[{self.workspace}] emptiness check on {self.table_name} "
                f"returned no row"
            )
        return not result["has_data"]

    async def get_exact_count(self) -> int:
        """Exact row count of this workspace. See ``BaseVectorStorage``.

        Same scope as ``is_empty`` and ``get_by_ids``: this table, filtered by
        ``workspace``. No ``except``: a failed read propagates.
        """
        async with self._flush_lock:
            if self._pending_vector_docs or self._pending_vector_deletes:
                raise StorageCapabilityError("pending_writes_not_flushed")

        query = (
            f"SELECT COUNT(*) AS row_count FROM {self.table_name} WHERE workspace=$1"
        )
        result = await self.db.query(query, [self.workspace])
        if not result or result.get("row_count") is None:
            raise RuntimeError(
                f"[{self.workspace}] row count on {self.table_name} returned no row"
            )
        return int(result["row_count"])

    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get vector data by its ID with read-your-writes against the buffer.

        The embedding column is stripped from BOTH the buffered and the
        SQL-fallback result (``__vector__``/``__id__`` from the buffer,
        ``content_vector`` from the row) so the shapes match each other and
        the other vector backends. The raw ``content_vector`` is a pgvector
        value that the asyncpg codec returns as a numpy array, which is not
        JSON-serializable and would break callers that return this dict in an
        API response (e.g. ``/graph/entity/edit``). Callers needing embeddings
        must use ``get_vectors_by_ids``.

        Response shape:
            ``{"id", "content", <payload fields>, "created_at"}`` — no
            embedding column, from either path.
        """
        async with self._flush_lock:
            if id in self._pending_vector_deletes:
                return None
            pending = self._pending_vector_docs.get(id)
            if pending is not None:
                doc = {
                    k: v
                    for k, v in pending.item.items()
                    if k not in ("__id__", "__vector__")
                }
                doc["id"] = id
                doc["created_at"] = int(pending.created_at.timestamp())
                return doc

        query = (
            f"SELECT *, EXTRACT(EPOCH FROM create_time)::BIGINT as created_at "
            f"FROM {self.table_name} WHERE workspace=$1 AND id=$2"
        )
        try:
            result = await self.db.query(query, [self.workspace, id])
            if result:
                row = dict(result)
                # Drop the embedding column: it is a numpy array (pgvector
                # codec) and not JSON-serializable; matches the buffered shape.
                row.pop("content_vector", None)
                return row
            return None
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error retrieving vector data for ID {id}: {e}"
            )
            return None

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get multiple vector docs by ID, preserving caller order.

        Pending deletes return ``None`` in their slot. Pending upserts are
        served from the buffer; remaining ids fall through to a single
        parameterized ``id = ANY($2)`` SQL query (replacing the previous
        string-built ``IN (...)`` form).

        Response shape: same buffered-vs-SQL inconsistency as
        ``get_by_id`` — see that docstring for details.
        """
        return await self._read_by_ids(ids, strict=False)

    async def get_by_ids_strict(self, ids: list[str]) -> list[dict[str, Any] | None]:
        """``get_by_ids`` that raises instead of reporting a failed read as a
        miss. See ``BaseVectorStorage.get_by_ids_strict``."""
        return await self._read_by_ids(ids, strict=True)

    async def _read_by_ids(
        self, ids: list[str], *, strict: bool
    ) -> list[dict[str, Any] | None]:
        if not ids:
            return []

        buffered: dict[str, dict[str, Any] | None] = {}
        remaining: list[str] = []
        async with self._flush_lock:
            for doc_id in ids:
                if doc_id in self._pending_vector_deletes:
                    buffered[doc_id] = None
                    continue
                pending = self._pending_vector_docs.get(doc_id)
                if pending is not None:
                    doc = {
                        k: v
                        for k, v in pending.item.items()
                        if k not in ("__id__", "__vector__")
                    }
                    doc["id"] = doc_id
                    doc["created_at"] = int(pending.created_at.timestamp())
                    buffered[doc_id] = doc
                    continue
                remaining.append(doc_id)

        id_map: dict[str, dict[str, Any]] = {}
        if remaining:
            query = (
                f"SELECT *, EXTRACT(EPOCH FROM create_time)::BIGINT as created_at "
                f"FROM {self.table_name} WHERE workspace=$1 AND id = ANY($2)"
            )
            try:
                results = await self.db.query(
                    query, [self.workspace, remaining], multirows=True
                )
                for record in results or []:
                    if record is None:
                        continue
                    record_dict = dict(record)
                    # Drop the (numpy / non-JSON-serializable) embedding column
                    # so the SQL shape matches the buffered shape.
                    record_dict.pop("content_vector", None)
                    row_id = record_dict.get("id")
                    if row_id is not None:
                        id_map[str(row_id)] = record_dict
            except Exception as e:
                if strict:
                    raise
                logger.error(
                    f"[{self.workspace}] Error retrieving vector data for IDs {ids}: {e}"
                )
                return []

        ordered_results: list[dict[str, Any] | None] = []
        for requested_id in ids:
            if requested_id in buffered:
                ordered_results.append(buffered[requested_id])
            else:
                ordered_results.append(id_map.get(str(requested_id)))
        return ordered_results

    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Get vector embeddings by ID, with read-your-writes against the buffer.

        Lazily embeds pending docs whose vector has not been computed yet,
        caches the result on the pending record (so the next flush reuses
        it), and falls through to a parameterized SQL query for ids not in
        the buffer.

        Embedding I/O runs *outside* ``_flush_lock`` so a slow embedding
        provider cannot block concurrent ``upsert`` / ``delete`` / read
        calls on this storage. The lock is re-acquired briefly to cache
        the result, and the pending record's identity is re-checked
        first: if a concurrent ``upsert`` / ``delete`` / ``drop`` replaced
        or removed the record during the embedding window, that ID is
        dropped from the response entirely — we neither cache the stale
        vector on the new/missing record nor return it to the caller, so
        callers cannot observe an embedding that no longer matches the
        current buffer state. Affected callers should treat the missing
        key the same as the existing "id was deleted before the call"
        case and retry if needed.
        """
        if not ids:
            return {}

        result: dict[str, list[float]] = {}
        remaining: list[str] = []
        docs_to_embed: list[tuple[str, _PendingPGVectorDoc]] = []
        async with self._flush_lock:
            for doc_id in ids:
                if doc_id in self._pending_vector_deletes:
                    continue
                pending = self._pending_vector_docs.get(doc_id)
                if pending is not None:
                    if pending.vector is None:
                        docs_to_embed.append((doc_id, pending))
                    else:
                        result[doc_id] = pending.vector.tolist()
                    continue
                remaining.append(doc_id)

        if docs_to_embed:
            contents = [pending_doc.item["content"] for _, pending_doc in docs_to_embed]
            batches = [
                contents[i : i + self._max_batch_size]
                for i in range(0, len(contents), self._max_batch_size)
            ]
            try:
                embeddings_list = await asyncio.gather(
                    *[
                        self.embedding_func(batch, context="document")
                        for batch in batches
                    ]
                )
            except Exception as e:
                logger.error(
                    f"[{self.workspace}] Error lazily embedding pending vectors "
                    f"(upserts={len(docs_to_embed)}): {e}"
                )
                raise
            embeddings = np.concatenate(embeddings_list)
            if len(embeddings) != len(docs_to_embed):
                raise RuntimeError(
                    f"[{self.workspace}] Embedding count mismatch: "
                    f"expected {len(docs_to_embed)}, got {len(embeddings)}"
                )

            # Re-acquire the lock just long enough to cache results on
            # the same record. The identity check gates BOTH the cache
            # write and the response entry: if the pending record was
            # swapped or removed during the embedding window (concurrent
            # upsert / delete / drop), the just-computed vector no longer
            # matches the current buffer state for this id, so we drop it
            # from the response rather than return a stale embedding.
            async with self._flush_lock:
                for i, ((doc_id, original_pending), embedding) in enumerate(
                    zip(docs_to_embed, embeddings), start=1
                ):
                    current = self._pending_vector_docs.get(doc_id)
                    if current is original_pending:
                        current.vector = embedding
                        result[doc_id] = embedding.tolist()
                    await _cooperative_yield(i)

        if not remaining:
            return result

        query = (
            f"SELECT id, content_vector FROM {self.table_name} "
            f"WHERE workspace=$1 AND id = ANY($2)"
        )
        try:
            results = await self.db.query(
                query, [self.workspace, remaining], multirows=True
            )
            for row in results or []:
                if not row or "content_vector" not in row or "id" not in row:
                    continue
                vector_data = row["content_vector"]
                try:
                    if isinstance(vector_data, (list, tuple)):
                        result[row["id"]] = list(vector_data)
                    elif isinstance(vector_data, str):
                        parsed = json.loads(vector_data)
                        if isinstance(parsed, list):
                            result[row["id"]] = parsed
                    elif hasattr(vector_data, "tolist"):
                        result[row["id"]] = vector_data.tolist()
                    elif hasattr(vector_data, "to_list") and callable(
                        vector_data.to_list
                    ):
                        result[row["id"]] = vector_data.to_list()
                except (json.JSONDecodeError, TypeError) as e:
                    logger.warning(
                        f"[{self.workspace}] Failed to parse vector data for ID {row['id']}: {e}"
                    )
        except Exception as e:
            logger.error(f"[{self.workspace}] Error getting vectors: {e}")

        return result

    async def drop(self) -> dict[str, str]:
        """Drop all rows scoped to this storage's workspace.

        The underlying table is shared across workspaces and is NOT
        dropped — this method issues ``DELETE FROM <table> WHERE
        workspace=$1`` and clears the pending buffers (queued
        upserts/deletes against rows that are about to disappear are
        meaningless).

        The same workspace-scoped delete is also issued against the kept
        legacy table (the un-suffixed table that the model-suffix
        migration leaves behind as a backup), when it still exists. The
        legacy->suffixed migration only runs while the suffixed table has
        no rows for the workspace; if a deliberate clear left this
        workspace's data behind in legacy, the next startup would migrate
        it back into the freshly-emptied suffixed table (resurrection).
        Only this workspace's legacy rows are removed, so other
        workspaces' legacy data and their pending one-time migration stay
        intact.

        Callable on an instance whose ``initialize()`` refused with
        ``VectorSpaceMismatchError``: that is the recovery
        `lightrag-rebuild-vdb` performs, and it converges because the
        legacy cleanup above removes the very rows the refusal was about.

        Concurrency contract:
            ``_flush_lock`` guards same-process flush / upsert / delete
            races only. Cross-worker buffered writes are NOT covered —
            another worker's pending buffer can flush stale rows back
            into the table immediately after this call returns. Callers
            running inside the LightRAG framework MUST hold
            ``pipeline_status["destructive_busy"] = True`` (acquired
            atomically via ``_acquire_destructive_busy``) for the entire
            duration of the drop; the ``/documents/clear`` endpoint
            already does this before invoking ``drop()`` on every
            storage. Direct callers (tests, ops scripts, debugging) are
            responsible for ensuring no other writer is touching this
            workspace.

        Returns:
            ``{"status": "success" | "error", "message": ...}``. Unlike
            ``delete()`` / ``delete_entity()`` / ``delete_entity_relation()``
            which re-raise on failure, ``drop()`` swallows the exception
            into the return dict — callers MUST inspect ``status`` to
            detect failure. The exception is also logged at ``error``
            level so a missed status check still leaves a trail.
        """
        try:
            async with self._flush_lock:
                self._pending_vector_docs.clear()
                self._pending_vector_deletes.clear()
                # The suffixed table may legitimately not exist: an
                # initialize() that refused with VectorSpaceMismatchError raised
                # BEFORE creating it, and that refusal is exactly what
                # `lightrag-rebuild-vdb` calls this method to clear. Nothing to
                # delete there is success, not an error -- the legacy cleanup
                # below is the part that actually clears the refusal.
                if await self.db.check_table_exists(self.table_name):
                    drop_sql = SQL_TEMPLATES["drop_specifiy_table_workspace"].format(
                        table_name=self.table_name
                    )
                    await self.db.execute(drop_sql, {"workspace": self.workspace})

                # Also clear this workspace's rows from the kept legacy table so
                # the next startup does not re-migrate the just-cleared data
                # back into the suffixed table. Skip when there is no separate
                # legacy table (no model suffix) or it no longer exists.
                if (
                    self.legacy_table_name
                    and self.legacy_table_name.lower() != self.table_name.lower()
                    and await self.db.check_table_exists(self.legacy_table_name)
                ):
                    legacy_drop_sql = SQL_TEMPLATES[
                        "drop_specifiy_table_workspace"
                    ].format(table_name=self.legacy_table_name)
                    await self.db.execute(
                        legacy_drop_sql, {"workspace": self.workspace}
                    )
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error dropping vector storage "
                f"{self.namespace}: {e}"
            )
            return {"status": "error", "message": str(e)}

    def model_container_name(self, model_name: str, embedding_dim: int) -> str | None:
        suffix = self._collection_suffix_for(model_name, embedding_dim)
        return f"{self.legacy_table_name}_{suffix}".lower() if suffix else None

    async def drop_sibling_models(
        self, vouched: Collection[str] = ()
    ) -> dict[str, str]:
        """Delete this workspace's rows from every other model's table.

        A sibling is a table named ``{base}_{model}_{dim}d`` visible on the
        search path, other than ``table_name``, that has both a ``workspace`` and a
        ``content_vector`` column -- the shape ``_pg_create_table`` gives it --
        so an unrelated table that happens to share the prefix is left alone.
        Rows are removed with the same workspace-scoped DELETE as ``drop()``;
        the tables stay, because they are shared with other workspaces. That
        evidence is always present, so ``vouched`` is unused. Same
        preconditions as ``drop()``.

        ``_flush_lock`` is not taken: no instance buffers writes for a
        sibling. The legacy table needs nothing here: ``drop()`` already
        cleared this workspace out of it, so an emptied sibling has nothing to
        migrate back on the next start.
        """
        try:
            tables = await _pg_vector_sibling_tables(
                self.db, self.legacy_table_name, self.table_name
            )
            cleared = []
            for name in tables:
                sql = SQL_TEMPLATES["drop_specifiy_table_workspace"].format(
                    table_name=name
                )
                await self.db.execute(sql, {"workspace": self.workspace})
                cleared.append(name)
            if cleared:
                logger.info(
                    f"[{self.workspace}] Cleared workspace rows from sibling "
                    f"model tables: {cleared}"
                )
            return {"status": "success", "message": "sibling models dropped"}
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error clearing sibling model tables "
                f"for {self.namespace}: {e}"
            )
            return {"status": "error", "message": str(e)}


def _parse_doc_status_datetime(
    dt_str: Any,
    context: str = "",
) -> datetime.datetime | None:
    """Convert a datetime value to a naive UTC datetime for database storage.

    Accepts `datetime.datetime` objects, `datetime.date` objects, or ISO-format
    strings. Returns None on failure (which may trigger a NOT NULL constraint
    violation if the column does not allow nulls).
    The optional context string (e.g. "[workspace] doc <id> created_at") is
    included in the error log to help locate the offending record.
    """
    if dt_str is None:
        return None
    if isinstance(dt_str, datetime.datetime):
        if dt_str.tzinfo is None:
            dt_str = dt_str.replace(tzinfo=timezone.utc)
        return dt_str.astimezone(timezone.utc).replace(tzinfo=None)
    if isinstance(dt_str, datetime.date):
        return datetime.datetime(
            dt_str.year, dt_str.month, dt_str.day, tzinfo=timezone.utc
        ).replace(tzinfo=None)
    try:
        dt = datetime.datetime.fromisoformat(dt_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).replace(tzinfo=None)
    except (ValueError, TypeError):
        logger.error(
            f"Unable to parse doc status datetime string"
            f"{f' ({context})' if context else ''}: {dt_str!r}"
        )
        return None


# Columns that the targeted-update path (update_doc_status_fields) may write.
# Column names are interpolated into SQL, so they MUST come from this whitelist
# — unknown keys raise instead of being quoted. created_at is deliberately
# absent: it is the immutable keyset sort key (update_doc_status_fields refuses
# it).
_DOC_STATUS_UPDATABLE_COLUMNS = frozenset(
    {
        "content_summary",
        "content_length",
        "chunks_count",
        "status",
        "file_path",
        "chunks_list",
        "track_id",
        "metadata",
        "error_msg",
        "content_hash",
        "updated_at",
    }
)
# JSONB columns serialized exactly like the batch upsert does (json.dumps).
_DOC_STATUS_JSON_COLUMNS = frozenset({"chunks_list", "metadata"})
# TIMESTAMP columns converted via _parse_doc_status_datetime like the upsert.
_DOC_STATUS_DATETIME_COLUMNS = frozenset({"updated_at", "created_at"})


@final
@dataclass
class PGDocStatusStorage(DocStatusStorage):
    db: PostgreSQLDB = field(default=None)

    supports_strict_point_reads: ClassVar[bool] = True

    # Bounded upper limit on the sample of conflicting doc IDs surfaced by the
    # source-conflict listing/repair APIs — never materialize the whole set.
    _CONFLICT_SAMPLE_CAP: ClassVar[int] = 32

    def __post_init__(self):
        validate_workspace(self.workspace)
        (
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
            self._max_delete_records_per_batch,
        ) = _resolve_pg_batch_limits()

    def _format_datetime_with_timezone(self, dt):
        """Convert datetime to ISO format string with timezone info"""
        if dt is None:
            return None
        # If no timezone info, assume it's UTC time (as stored in database)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        # If datetime already has timezone info, keep it as is
        return dt.isoformat()

    async def initialize(self):
        async with get_data_init_lock():
            if self.db is None:
                self.db = await ClientManager.get_client(
                    vector_storage=self.global_config.get("vector_storage")
                )

            # Implement workspace priority: PostgreSQLDB.workspace > self.workspace > "default"
            if self.db.workspace:
                # Use PostgreSQLDB's workspace (highest priority)
                logger.info(
                    f"Using PG_WORKSPACE environment variable: '{self.db.workspace}' (overriding '{self.workspace}/{self.namespace}')"
                )
                self.workspace = self.db.workspace
            elif hasattr(self, "workspace") and self.workspace:
                # Use storage class's workspace (medium priority)
                pass
            else:
                # Use "default" for compatibility (lowest priority)
                self.workspace = "default"

            # NOTE: Table creation is handled by PostgreSQLDB.initdb() during initialization
            # No need to create table here as it's already created in the TABLES dict

    async def finalize(self):
        if self.db is not None:
            await ClientManager.release_client(self.db)
            self.db = None

    async def filter_keys(self, keys: set[str]) -> set[str]:
        """Filter out duplicated content"""
        if not keys:
            return set()

        table_name = namespace_to_table_name(self.namespace)
        sql = f"SELECT id FROM {table_name} WHERE workspace=$1 AND id = ANY($2)"
        params = {"workspace": self.workspace, "ids": list(keys)}
        try:
            res = await self.db.query(sql, list(params.values()), multirows=True)
            if res:
                exist_keys = [key["id"] for key in res]
            else:
                exist_keys = []
            new_keys = set([s for s in keys if s not in exist_keys])
            # print(f"keys: {keys}")
            # print(f"new_keys: {new_keys}")
            return new_keys
        except Exception as e:
            logger.error(
                f"[{self.workspace}] PostgreSQL database,\nsql:{sql},\nparams:{params},\nerror:{e}"
            )
            raise

    async def get_by_id(self, id: str) -> Union[dict[str, Any], None]:
        sql = "select * from LIGHTRAG_DOC_STATUS where workspace=$1 and id=$2"
        params = {"workspace": self.workspace, "id": id}
        result = await self.db.query(sql, list(params.values()), True)
        if result is None or result == []:
            return None
        else:
            # Parse chunks_list JSON string back to list
            chunks_list = result[0].get("chunks_list", [])
            if isinstance(chunks_list, str):
                try:
                    chunks_list = json.loads(chunks_list)
                except json.JSONDecodeError:
                    chunks_list = []

            # Parse metadata JSON string back to dict
            metadata = result[0].get("metadata", {})
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}

            # Convert datetime objects to ISO format strings with timezone info
            created_at = self._format_datetime_with_timezone(result[0]["created_at"])
            updated_at = self._format_datetime_with_timezone(result[0]["updated_at"])

            return dict(
                content_length=result[0]["content_length"],
                content_summary=result[0]["content_summary"],
                status=result[0]["status"],
                chunks_count=result[0]["chunks_count"],
                created_at=created_at,
                updated_at=updated_at,
                file_path=result[0]["file_path"],
                chunks_list=chunks_list,
                metadata=metadata,
                error_msg=result[0].get("error_msg"),
                track_id=result[0].get("track_id"),
                content_hash=result[0].get("content_hash"),
            )

    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get doc_chunks data by multiple IDs."""
        if not ids:
            return []

        sql = "SELECT * FROM LIGHTRAG_DOC_STATUS WHERE workspace=$1 AND id = ANY($2)"
        params = {"workspace": self.workspace, "ids": ids}

        results = await self.db.query(sql, list(params.values()), True)

        if not results:
            return []

        processed_map: dict[str, dict[str, Any]] = {}
        for row in results:
            # Parse chunks_list JSON string back to list
            chunks_list = row.get("chunks_list", [])
            if isinstance(chunks_list, str):
                try:
                    chunks_list = json.loads(chunks_list)
                except json.JSONDecodeError:
                    chunks_list = []

            # Parse metadata JSON string back to dict
            metadata = row.get("metadata", {})
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}

            # Convert datetime objects to ISO format strings with timezone info
            created_at = self._format_datetime_with_timezone(row["created_at"])
            updated_at = self._format_datetime_with_timezone(row["updated_at"])

            processed_map[str(row.get("id"))] = {
                "content_length": row["content_length"],
                "content_summary": row["content_summary"],
                "status": row["status"],
                "chunks_count": row["chunks_count"],
                "created_at": created_at,
                "updated_at": updated_at,
                "file_path": row["file_path"],
                "chunks_list": chunks_list,
                "metadata": metadata,
                "error_msg": row.get("error_msg"),
                "track_id": row.get("track_id"),
                "content_hash": row.get("content_hash"),
            }

        ordered_results: list[dict[str, Any] | None] = []
        for requested_id in ids:
            ordered_results.append(processed_map.get(str(requested_id)))

        return ordered_results

    async def get_doc_by_file_path(self, file_path: str) -> Union[dict[str, Any], None]:
        """Get document by file path

        Args:
            file_path: The file path to search for

        Returns:
            Union[dict[str, Any], None]: Document data if found, None otherwise
            Returns the same format as get_by_id method
        """
        sql = "select * from LIGHTRAG_DOC_STATUS where workspace=$1 and file_path=$2"
        params = {"workspace": self.workspace, "file_path": file_path}
        result = await self.db.query(sql, list(params.values()), True)

        if result is None or result == []:
            return None
        else:
            # Parse chunks_list JSON string back to list
            chunks_list = result[0].get("chunks_list", [])
            if isinstance(chunks_list, str):
                try:
                    chunks_list = json.loads(chunks_list)
                except json.JSONDecodeError:
                    chunks_list = []

            # Parse metadata JSON string back to dict
            metadata = result[0].get("metadata", {})
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}

            # Convert datetime objects to ISO format strings with timezone info
            created_at = self._format_datetime_with_timezone(result[0]["created_at"])
            updated_at = self._format_datetime_with_timezone(result[0]["updated_at"])

            return dict(
                content_length=result[0]["content_length"],
                content_summary=result[0]["content_summary"],
                status=result[0]["status"],
                chunks_count=result[0]["chunks_count"],
                created_at=created_at,
                updated_at=updated_at,
                file_path=result[0]["file_path"],
                chunks_list=chunks_list,
                metadata=metadata,
                error_msg=result[0].get("error_msg"),
                track_id=result[0].get("track_id"),
                content_hash=result[0].get("content_hash"),
            )

    async def get_doc_by_file_basename(
        self, basename: str
    ) -> tuple[str, dict[str, Any]] | None:
        """PG-native override of basename-based document lookup.

        Replaces the base-class full-table scan with a database-level query on
        the canonical ``file_path`` column. The caller is responsible for
        passing an already-canonical basename; storage performs an exact match
        only.

        ``file_path`` is one-to-many (duplicate-attempt ``dup-*`` rows keep the
        same canonical basename); this returns the single PRIMARY
        (``metadata.is_duplicate != true``) row — callers doing identity checks
        / dedup want the document, never a duplicate marker. When only
        duplicate markers remain (primary deleted) the basename is free again
        and this returns ``None``.
        """
        if not basename:
            return None

        if basename == "unknown_source":
            return None

        # COALESCE((metadata->>'is_duplicate')::boolean, false) excludes
        # duplicate-marker rows; NULL/absent metadata keys coalesce to false
        # (primary). metadata is JSONB, so ->> yields 'true'/'false' text that
        # casts cleanly; a non-boolean value raises and propagates (fail
        # closed) rather than silently matching.
        sql = (
            "SELECT * FROM LIGHTRAG_DOC_STATUS "
            "WHERE workspace=$1 AND file_path = $2 "
            "AND COALESCE((metadata->>'is_duplicate')::boolean, false) = false "
            "ORDER BY created_at ASC, id ASC LIMIT 1"
        )
        params = [self.workspace, basename]

        result = await self.db.query(sql, params, True)
        if not result:
            return None
        row = result[0]

        chunks_list = row.get("chunks_list", [])
        if isinstance(chunks_list, str):
            try:
                chunks_list = json.loads(chunks_list)
            except json.JSONDecodeError:
                chunks_list = []

        metadata = row.get("metadata", {})
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        created_at = self._format_datetime_with_timezone(row["created_at"])
        updated_at = self._format_datetime_with_timezone(row["updated_at"])

        doc = dict(
            content_length=row["content_length"],
            content_summary=row["content_summary"],
            status=row["status"],
            chunks_count=row["chunks_count"],
            created_at=created_at,
            updated_at=updated_at,
            file_path=row["file_path"],
            chunks_list=chunks_list,
            metadata=metadata,
            error_msg=row.get("error_msg"),
            track_id=row.get("track_id"),
            content_hash=row.get("content_hash"),
        )
        return str(row["id"]), doc

    async def get_doc_by_content_hash(
        self, content_hash: str, *, exclude_doc_id: str | None = None
    ) -> tuple[str, dict[str, Any]] | None:
        """PG-native override of content-hash document lookup.

        Replaces the base-class full-table scan with an indexed query on
        ``workspace + content_hash``. Empty strings are treated as a miss
        to align with the partial-index predicate. For deduplication, apply the base
        exclusions before applying the limit.
        """
        if not content_hash:
            return None

        params: list[Any] = [self.workspace, content_hash]
        exclude_clause = ""
        if exclude_doc_id is not None:
            params.append(exclude_doc_id)
            # Same ``::boolean`` reading of the flag as ``_PRIMARY_PREDICATE``:
            # a non-boolean value raises instead of silently deciding. Both
            # compared fields are COALESCEd because a NULL would make the whole
            # NOT (...) NULL, and a WHERE that is NULL drops the row: a
            # repair-demoted holder (no ``duplicate_kind``) would be excluded.
            exclude_param = f"${len(params)}"
            exclude_clause = (
                f" AND id <> {exclude_param}"
                " AND NOT (COALESCE((metadata->>'is_duplicate')::boolean, false)"
                " AND (COALESCE(metadata->>'duplicate_kind', '') = 'content_hash'"
                f" OR COALESCE(metadata->>'original_doc_id', '') = {exclude_param}))"
            )
        sql = (
            "SELECT * FROM LIGHTRAG_DOC_STATUS "
            f"WHERE workspace=$1 AND content_hash=$2{exclude_clause} "
            "ORDER BY created_at ASC, id ASC LIMIT 1"
        )
        result = await self.db.query(sql, params, True)
        if not result:
            return None
        row = result[0]

        chunks_list = row.get("chunks_list", [])
        if isinstance(chunks_list, str):
            try:
                chunks_list = json.loads(chunks_list)
            except json.JSONDecodeError:
                chunks_list = []

        metadata = row.get("metadata", {})
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}

        created_at = self._format_datetime_with_timezone(row["created_at"])
        updated_at = self._format_datetime_with_timezone(row["updated_at"])

        doc = dict(
            content_length=row["content_length"],
            content_summary=row["content_summary"],
            status=row["status"],
            chunks_count=row["chunks_count"],
            created_at=created_at,
            updated_at=updated_at,
            file_path=row["file_path"],
            chunks_list=chunks_list,
            metadata=metadata,
            error_msg=row.get("error_msg"),
            track_id=row.get("track_id"),
            content_hash=row.get("content_hash"),
        )
        return str(row["id"]), doc

    # SQL predicate isolating PRIMARY (non-duplicate) rows. metadata is JSONB,
    # so ->> yields 'true'/'false' text that casts cleanly; a NULL/absent key
    # coalesces to false (primary), and a non-boolean value raises and
    # propagates (fail closed) rather than silently matching.
    _PRIMARY_PREDICATE = "COALESCE((metadata->>'is_duplicate')::boolean, false) = false"

    async def resolve_doc_source_strict(
        self, canonical_source_key: str
    ) -> SourceResolution:
        """Typed, conflict-aware source resolution (see base contract).

        Fetches up to two PRIMARY rows for the canonical basename and maps
        0/1/≥2 → Absent/Unique/Conflict. When two are found the exact count is
        an indexed ``COUNT(*)`` on the same predicate. Every asyncpg
        transport/server error propagates out of ``db.query`` (nothing here
        swallows it), so a returned ``SourceAbsent`` IS a confirmed absence.
        """
        if not canonical_source_key or canonical_source_key == "unknown_source":
            return SourceAbsent()

        sql = (
            "SELECT id, status, created_at, updated_at, file_path, track_id, "
            "metadata FROM LIGHTRAG_DOC_STATUS "
            "WHERE workspace=$1 AND file_path=$2 "
            f"AND {self._PRIMARY_PREDICATE} "
            "ORDER BY created_at ASC, id ASC LIMIT 2"
        )
        rows = await self.db.query(sql, [self.workspace, canonical_source_key], True)
        if not rows:
            return SourceAbsent()
        if len(rows) == 1:
            row = rows[0]
            return SourceUnique(
                doc_id=str(row["id"]),
                doc=self._pg_scheduling_record_from_row(row, strict=True),
            )
        # ≥2 primary candidates: exact count is cheap on the indexed predicate.
        count_row = await self.db.query(
            "SELECT COUNT(*) AS c FROM LIGHTRAG_DOC_STATUS "
            "WHERE workspace=$1 AND file_path=$2 "
            f"AND {self._PRIMARY_PREDICATE}",
            [self.workspace, canonical_source_key],
        )
        candidate_count = int(count_row["c"]) if count_row else None
        return SourceConflict(
            candidate_count=candidate_count,
            sample_doc_ids=tuple(sorted(str(r["id"]) for r in rows)),
        )

    async def resolve_doc_sources_strict(
        self, canonical_source_keys: Sequence[str]
    ) -> dict[str, SourceResolution]:
        """Resolve exact basenames in one query for a source check batch.

        Count all primaries before DISTINCT ON keeps the first row per name.
        LEAD supplies the second id in the same order as the single lookup,
        so even a large conflict returns just one row and two sample ids.
        """
        result: dict[str, SourceResolution] = dict.fromkeys(
            canonical_source_keys, SourceAbsent()
        )
        keys = [key for key in result if key and key != "unknown_source"]
        if not keys:
            return result

        # PostgreSQL can reorder WHERE predicates on a sequential scan. Fence
        # the requested rows before casting is_duplicate so malformed metadata
        # on an unrelated file (or workspace) cannot fail this batch.
        sql = f"""
            WITH requested AS MATERIALIZED (
                SELECT file_path, id, status, created_at, updated_at, track_id, metadata
                FROM LIGHTRAG_DOC_STATUS
                WHERE workspace = $1 AND file_path = ANY($2::text[])
            )
            SELECT DISTINCT ON (file_path) requested.*,
                COUNT(*) OVER candidates AS candidate_count,
                LEAD(id) OVER candidates AS second_id
            FROM requested
            WHERE {self._PRIMARY_PREDICATE}
            WINDOW candidates AS (
                PARTITION BY file_path ORDER BY created_at, id
                ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
            )
            ORDER BY file_path, created_at, id
        """
        rows = await self.db.query(sql, [self.workspace, keys], multirows=True)
        for row in rows:
            key = row["file_path"]
            candidate_count = int(row["candidate_count"])
            if candidate_count == 1:
                result[key] = SourceUnique(
                    doc_id=str(row["id"]),
                    doc=self._pg_scheduling_record_from_row(row, strict=True),
                )
            else:
                result[key] = SourceConflict(
                    candidate_count=candidate_count,
                    sample_doc_ids=tuple(
                        sorted((str(row["id"]), str(row["second_id"])))
                    ),
                )
        return result

    async def get_by_id_strict(self, id: str) -> Union[dict[str, Any], None]:
        """Strict point read: complete-or-raise (base contract).

        ``db.query`` propagates every transport/server error, so a ``None``
        from the aligned legacy read is a confirmed absence.
        """
        return await self.get_by_id(id)

    # ------------------------------------------------------------------
    # Memory-bounding scheduling API (Phase 1)
    # ------------------------------------------------------------------

    @staticmethod
    def _decode_cursor(opaque: str) -> tuple[datetime.datetime | None, str]:
        """Decode an opaque page cursor into (created_at, id).

        The opaque form is ``json.dumps([created_at_iso | None, id])``
        produced by ``_encode_cursor``. A ``None`` first element marks the
        NULL-created_at bucket (corrupt rows, sorted FIRST — see the page
        docstring); a string round-trips exactly through
        ``datetime.fromisoformat`` (microseconds preserved) and is normalized
        back to the naive-UTC form the TIMESTAMP column stores, so the
        parameterized row-value comparison resumes at exactly the last
        consumed key. Any payload other than that two-element list raises
        :class:`~lightrag.exceptions.StorageControlPlaneError`.
        """
        try:
            decoded = json.loads(opaque)
            if not isinstance(decoded, list) or len(decoded) != 2:
                raise ValueError("cursor must be a two-element list")
            created_iso, doc_id = decoded
            if not isinstance(doc_id, str):
                raise ValueError("cursor id must be a string")
            if created_iso is None:
                return None, doc_id
            if not isinstance(created_iso, str):
                raise ValueError("cursor created_at must be a string or null")
            created = datetime.datetime.fromisoformat(created_iso)
        except (ValueError, TypeError) as e:
            raise StorageControlPlaneError(
                f"Malformed scheduling cursor for PGDocStatusStorage: {e}"
            ) from e
        if created.tzinfo is not None:
            created = created.astimezone(timezone.utc).replace(tzinfo=None)
        return created, doc_id

    def _encode_cursor(self, row: dict[str, Any]) -> str:
        """Encode the keyset key of a returned DB row as an opaque cursor.

        Rows with a NULL created_at (corrupt writes — the column defaults to
        CURRENT_TIMESTAMP) sort FIRST and encode as ``[null, id]`` so the
        sweep traverses past them instead of losing them behind a row-value
        comparison that NULL can never satisfy (matching the JSON/Redis
        backends, which sort a missing created_at first as "")."""
        created = row.get("created_at")
        if not isinstance(created, datetime.datetime):
            return json.dumps([None, str(row["id"])])
        return json.dumps(
            [self._format_datetime_with_timezone(created), str(row["id"])]
        )

    def _pg_scheduling_record_from_row(
        self, row: dict[str, Any], *, strict: bool
    ) -> DocSchedulingRecord | None:
        """Project one DB row; strict raises on unusable rows, relaxed returns
        None (the row was still returned by the scan and stays consumed)."""
        doc_id = str(row.get("id") or "")
        try:
            if not doc_id:
                raise KeyError("id")
            status = DocStatus(str(row["status"]))
            created_raw = row["created_at"]
            if not isinstance(created_raw, datetime.datetime):
                raise TypeError("created_at must be a timestamp")
            updated_raw = row.get("updated_at") or created_raw
            if not isinstance(updated_raw, datetime.datetime):
                raise TypeError("updated_at must be a timestamp")
            metadata = row.get("metadata")
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}
            return DocSchedulingRecord(
                id=doc_id,
                status=status,
                created_at=self._format_datetime_with_timezone(created_raw),
                updated_at=self._format_datetime_with_timezone(updated_raw),
                file_path=row.get("file_path") or "no-file-path",
                track_id=row.get("track_id"),
                has_custom_chunk_journal=isinstance(
                    metadata.get(CUSTOM_CHUNK_PATCH_METADATA_KEY), dict
                ),
            )
        except (KeyError, TypeError, ValueError) as e:
            logger.error(
                f"[{self.workspace}] Unusable scheduling row "
                f"{doc_id or '<unknown>'}: {e}"
            )
            if strict:
                raise
            return None

    async def get_docs_by_statuses_page(
        self,
        statuses: list[DocStatus],
        *,
        limit: int,
        position: CursorPosition = CURSOR_START,
        strict: bool = False,
    ) -> DocStatusPage:
        """Bounded keyset page over LIGHTRAG_DOC_STATUS.

        **One parenthesised branch per status, UNION ALL'd**, each carrying the
        same keyset predicate, the same ``ORDER BY created_at ASC NULLS FIRST,
        id ASC`` and the same ``LIMIT``; the wrapper re-sorts and re-limits. That
        shape is what lets the planner MergeAppend ordered index scans on
        ``idx_lightrag_doc_status_ws_status_created_nf_id``.

        It replaced a single ``status = ANY($2)`` query, which read as if the
        planner would combine per-status index ranges under the LIMIT. Measured
        instead, on 60k rows: one status was a bitmap scan plus a top-N sort of
        7583 rows, and TWO statuses — the AUTO sweep's own shape — was a full
        ``Seq Scan`` of the table plus a sort, every page. Page *memory* was
        bounded (top-N heapsort keeps ``limit`` rows), so the RSS claim held, but
        the I/O was O(table) per page, making a full sweep O(n²/page_size).
        With the branch form the same two-status page is an ordered index scan
        touching 501 rows, 14.8ms → 0.29ms.

        The consumed-frontier rules survive the rewrite. ``next_position`` is the
        last RETURNED row's key: an unreturned row is either one of the fetched
        rows outside the top-``limit`` window (so above the frontier), or beyond
        a branch that hit its own LIMIT — and that branch's last fetched row is
        itself ≥ the frontier, since otherwise all of its rows would have fitted
        in the window. ``returned < limit`` still proves exhaustion, because the
        union can only be short when every branch was short.

        Consumed-position contract (SQL-side filtering makes it trivial):
        every predicate — workspace and status membership — is part of the DB
        scan itself, so the database skips non-matching rows and keeps scanning
        until LIMIT rows are collected or the keyset range ends. The rows
        returned by the query therefore ARE the consumed frontier:

        * ``next_position`` = key of the LAST RETURNED row, and
        * ``returned < limit`` proves the (unfiltered) keyset range is
          exhausted — the scan only stops early when the range ends, so a
          short page can never hide rows that were merely filtered out
          (unlike client-side filtering, where a fully-filtered page must
          still advance without terminating).

        ``strict=True``: any DB error or row-conversion failure raises without
        returning partial docs or a cursor (single round-trip — there is no
        partial-page surface). In relaxed mode an unusable row is skipped from
        the projection but stays consumed (it was returned by the scan).

        NULL created_at (corrupt writes): such rows sort FIRST
        (``NULLS FIRST``, mirroring JSON/Redis where a missing created_at
        sorts first as "") and the keyset comparison is bucket-aware — a
        plain ``(created_at, id) > ($c, $i)`` row-value comparison evaluates
        to NULL for them, which would silently starve them out of every page
        after the first, violating the strict complete-or-raise promise.
        They therefore stay reachable: raised under strict, skipped (but
        consumed) under relaxed.
        """
        if limit <= 0:
            raise ValueError(f"page limit must be positive, got {limit}")
        if not statuses or position is CURSOR_END:
            return DocStatusPage(docs={}, next_position=CURSOR_END)

        params: list[Any] = [self.workspace]

        # The keyset predicate is identical in every branch; build it once.
        cursor_sql = ""
        if isinstance(position, CursorAfter):
            cur_created, cur_id = self._decode_cursor(position.opaque)
            if cur_created is None:
                # Cursor inside the NULL bucket (sorted first): continue
                # through the remaining NULL rows by id, then everything
                # with a real timestamp.
                params.append(cur_id)
                cursor_sql = (
                    f" AND ((created_at IS NULL AND id > ${len(params)}) "
                    "OR created_at IS NOT NULL)"
                )
            else:
                # Past the NULL bucket: only real-timestamp rows can follow.
                params.append(cur_created)
                params.append(cur_id)
                cursor_sql = (
                    " AND created_at IS NOT NULL AND "
                    f"(created_at, id) > (${len(params) - 1}::timestamp, "
                    f"${len(params)})"
                )
        params.append(limit)
        limit_param = len(params)

        order_by = "ORDER BY created_at ASC NULLS FIRST, id ASC"
        branches: list[str] = []
        for status in statuses:
            params.append(status.value)
            branches.append(
                "(SELECT id, status, created_at, updated_at, file_path, "
                "track_id, metadata FROM LIGHTRAG_DOC_STATUS "
                f"WHERE workspace=$1 AND status=${len(params)}{cursor_sql} "
                f"{order_by} LIMIT ${limit_param})"
            )
        if len(branches) == 1:
            sql = branches[0]
        else:
            sql = (
                f"SELECT * FROM ({' UNION ALL '.join(branches)}) u "
                f"{order_by} LIMIT ${limit_param}"
            )

        # Any asyncpg error propagates out of db.query — strict pages never
        # commit a new cursor on failure.
        rows = await self.db.query(sql, params, multirows=True) or []

        docs: dict[str, DocSchedulingRecord] = {}
        for row in rows:
            record = self._pg_scheduling_record_from_row(row, strict=strict)
            if record is None:
                continue  # relaxed skip is still consumed (see docstring)
            docs[record.id] = record

        if len(rows) < limit:
            next_position: CursorPosition = CURSOR_END
        else:
            next_position = CursorAfter(self._encode_cursor(rows[-1]))
        return DocStatusPage(docs=docs, next_position=next_position)

    async def count_docs_by_statuses(
        self, statuses: list[DocStatus], *, strict: bool = True
    ) -> int:
        """Fail-closed status count: an accurate number or an exception.

        Unlike ``get_status_counts`` implementations that swallow errors,
        every DB failure propagates — admission control treats an error as
        "refuse", never as "capacity available".
        """
        if not statuses:
            return 0
        sql = (
            'SELECT COUNT(*) AS "count" FROM LIGHTRAG_DOC_STATUS '
            "WHERE workspace=$1 AND status = ANY($2)"
        )
        row = await self.db.query(sql, [self.workspace, [s.value for s in statuses]])
        if row is None or row.get("count") is None:
            raise StorageControlPlaneError(
                f"[{self.workspace}] COUNT query returned no row for "
                "count_docs_by_statuses; refusing to report a count"
            )
        return int(row["count"])

    def _prepare_doc_status_field_value(self, column: str, value: Any) -> Any:
        """Serialize one field for a targeted UPDATE/INSERT, matching the
        batch upsert's handling of JSONB and TIMESTAMP columns."""
        if column in _DOC_STATUS_JSON_COLUMNS:
            return value if isinstance(value, str) else json.dumps(value)
        if column in _DOC_STATUS_DATETIME_COLUMNS:
            return _parse_doc_status_datetime(
                value, f"[{self.workspace}] doc status {column}"
            )
        return value

    async def update_doc_status_fields(
        self,
        doc_id: str,
        fields: dict[str, Any],
        *,
        missing_ok: bool = False,
    ) -> None:
        """Targeted single-row UPDATE of the given fields only.

        ``created_at`` is refused (immutable keyset sort key); unknown field
        names are refused too — column names are interpolated into SQL and
        must come from the whitelist. 0 rows updated raises
        :class:`~lightrag.exceptions.StorageRecordNotFoundError` unless
        ``missing_ok=True``.
        """
        if "created_at" in fields:
            raise ValueError(
                "created_at is an immutable scheduling sort key and cannot "
                "be changed via update_doc_status_fields"
            )
        unknown = set(fields) - _DOC_STATUS_UPDATABLE_COLUMNS
        if unknown:
            raise ValueError(
                f"update_doc_status_fields received unknown doc_status "
                f"column(s): {sorted(unknown)}"
            )
        if not fields:
            # Nothing to write; still honour the existence contract.
            row = await self.db.query(
                "SELECT id FROM LIGHTRAG_DOC_STATUS WHERE workspace=$1 AND id=$2",
                [self.workspace, doc_id],
            )
            if row is None and not missing_ok:
                raise StorageRecordNotFoundError(doc_id)
            return

        params: list[Any] = [self.workspace, doc_id]
        set_clauses: list[str] = []
        for column, value in fields.items():
            params.append(self._prepare_doc_status_field_value(column, value))
            set_clauses.append(f"{column} = ${len(params)}")
        sql = (
            "UPDATE LIGHTRAG_DOC_STATUS SET "
            + ", ".join(set_clauses)
            + " WHERE workspace=$1 AND id=$2 RETURNING id"
        )
        row = await self.db.query(sql, params)
        if row is None:
            if missing_ok:
                return
            raise StorageRecordNotFoundError(doc_id)

    # ------------------------------------------------------------------
    # Strict batch read
    # ------------------------------------------------------------------

    async def get_docs_by_ids(
        self,
        doc_ids: Sequence[str],
        *,
        strict: bool = False,
    ) -> dict[str, DocSchedulingRecord]:
        """Batch strict read of scheduling records (see base contract).

        One indexed round-trip (``WHERE workspace=$1 AND id = ANY($2)``): a
        missing id is positively confirmed absent (simply not in the result
        set) and omitted. ``strict=True`` fails the WHOLE call — any asyncpg
        error propagates out of ``db.query`` and any returned row that cannot
        be projected raises — rather than returning a partial mapping the
        feeder would mistake for stale ids. Results use the lightweight
        projection (no chunks / full content).
        """
        ids = [str(d) for d in doc_ids]
        if not ids:
            return {}
        sql = (
            "SELECT id, status, created_at, updated_at, file_path, track_id, "
            "metadata FROM LIGHTRAG_DOC_STATUS "
            "WHERE workspace=$1 AND id = ANY($2)"
        )
        rows = await self.db.query(sql, [self.workspace, ids], multirows=True) or []
        result: dict[str, DocSchedulingRecord] = {}
        for row in rows:
            record = self._pg_scheduling_record_from_row(row, strict=strict)
            if record is None:
                continue  # relaxed skip of an unusable row (still consumed)
            result[record.id] = record
        return result

    async def get_full_docs_by_ids(
        self,
        doc_ids: Sequence[str],
        *,
        strict: bool = False,
    ) -> dict[str, DocProcessingStatus]:
        """Batch hydration of FULL DocProcessingStatus records (see base contract).

        One indexed round-trip (``SELECT * ... WHERE workspace=$1 AND id =
        ANY($2)``) mirroring :meth:`get_docs_by_ids`, but reusing the SAME raw
        -> :class:`DocProcessingStatus` normalisation as
        :meth:`get_docs_by_statuses` so every full field (content_summary /
        content_length / chunks_list / metadata / ...) is populated. A missing
        id is positively confirmed absent (simply not in the result set) and
        omitted. ``strict=True`` fails the WHOLE call — any asyncpg error
        propagates out of ``db.query`` and any row that cannot be converted
        raises — rather than returning a partial mapping the scheduler would
        mistake for stale ids.
        """
        ids = [str(d) for d in doc_ids]
        if not ids:
            return {}
        sql = "SELECT * FROM LIGHTRAG_DOC_STATUS WHERE workspace=$1 AND id = ANY($2)"
        rows = await self.db.query(sql, [self.workspace, ids], multirows=True) or []
        result: dict[str, DocProcessingStatus] = {}
        for element in rows:
            try:
                result[element["id"]] = self._pg_doc_processing_status_from_row(element)
            except (KeyError, TypeError) as e:
                doc_id_hint = element.get("id", "<unknown>") if element else "<unknown>"
                logger.error(
                    f"[{self.workspace}] Skipping document '{doc_id_hint}' — "
                    f"required field missing or wrong type while parsing DB row: {e!r}"
                )
                if strict:
                    raise
                continue
        return result

    # ------------------------------------------------------------------
    # Source-conflict listing and explicit CAS repair
    # ------------------------------------------------------------------

    @staticmethod
    def _conflict_fingerprint(sorted_doc_ids: list[str]) -> str:
        """Deterministic digest over candidate doc IDs in stable sort order."""
        digest = hashlib.sha256()
        for doc_id in sorted_doc_ids:
            digest.update(doc_id.encode("utf-8"))
            digest.update(b"\x00")
        return digest.hexdigest()

    @staticmethod
    def _decode_conflict_cursor(opaque: str) -> str:
        try:
            key = json.loads(opaque)
            if not isinstance(key, str):
                raise ValueError("conflict cursor must be a string")
        except (ValueError, TypeError) as e:
            raise StorageControlPlaneError(
                f"Malformed source-conflict cursor for PGDocStatusStorage: {e}"
            ) from e
        return key

    async def list_source_conflicts_page(
        self,
        *,
        limit: int,
        position: CursorPosition = CURSOR_START,
    ) -> SourceConflictPage:
        """Page canonical source keys with >1 primary candidate (see base).

        ``GROUP BY file_path HAVING COUNT(*) >= 2`` over PRIMARY rows only,
        keyset-ordered by the canonical key so pages are stable and bounded.
        Each key's bounded sample is fetched with its own ``ORDER BY id LIMIT
        _CONFLICT_SAMPLE_CAP`` query, so no group ever materializes its whole
        candidate set.
        """
        if limit <= 0:
            raise ValueError(f"page limit must be positive, got {limit}")
        if position is CURSOR_END:
            return SourceConflictPage(conflicts=(), next_position=CURSOR_END)
        params: list[Any] = [self.workspace]
        sql = (
            "SELECT file_path, COUNT(*) AS c FROM LIGHTRAG_DOC_STATUS "
            f"WHERE workspace=$1 AND {self._PRIMARY_PREDICATE} "
            "AND file_path IS NOT NULL "
            "AND file_path NOT IN ('', 'unknown_source', 'no-file-path')"
        )
        if isinstance(position, CursorAfter):
            params.append(self._decode_conflict_cursor(position.opaque))
            sql += f" AND file_path > ${len(params)}"
        params.append(limit)
        sql += (
            " GROUP BY file_path HAVING COUNT(*) >= 2 "
            f"ORDER BY file_path ASC LIMIT ${len(params)}"
        )
        rows = await self.db.query(sql, params, multirows=True) or []

        conflicts: list[SourceConflictSummary] = []
        for row in rows:
            key = row["file_path"]
            sample = (
                await self.db.query(
                    "SELECT id FROM LIGHTRAG_DOC_STATUS "
                    f"WHERE workspace=$1 AND file_path=$2 AND {self._PRIMARY_PREDICATE} "
                    "ORDER BY id ASC LIMIT $3",
                    [self.workspace, key, self._CONFLICT_SAMPLE_CAP],
                    multirows=True,
                )
                or []
            )
            conflicts.append(
                SourceConflictSummary(
                    canonical_source_key=key,
                    candidate_count=int(row["c"]),
                    sample_doc_ids=tuple(str(r["id"]) for r in sample),
                )
            )

        if len(rows) < limit:
            next_position: CursorPosition = CURSOR_END
        else:
            next_position = CursorAfter(
                json.dumps(rows[-1]["file_path"], ensure_ascii=False)
            )
        return SourceConflictPage(
            conflicts=tuple(conflicts), next_position=next_position
        )

    async def repair_source_conflict(
        self,
        canonical_source_key: str,
        *,
        primary_doc_id: str,
        expected_candidate_count: int,
        expected_candidate_fingerprint: str,
        dry_run: bool = True,
    ) -> SourceConflictRepairResult:
        """Demote all-but-one primary to duplicate, CAS-guarded (see base).

        The candidate set is re-read ``FOR UPDATE`` inside ONE transaction, so
        the count/fingerprint recomputation, the CAS check and the demotions
        are atomic with respect to the rows it SAW. ``FOR UPDATE`` takes no
        predicate lock, so it cannot block a new primary being INSERTED for the
        same canonical key mid-repair — see the base contract for what
        ``committed`` does and does not claim, and for the caller-side locks
        that serialize repair against enqueue. dry-run reports the current
        count/fingerprint without mutating; commit refuses
        (:class:`SourceConflictRepairCASError`) when they no longer match the
        operator-echoed expectation. Losing candidates get
        ``metadata.is_duplicate=true`` + ``original_doc_id=primary_doc_id`` in
        the same transaction; content is never deleted. ``primary_doc_id`` not
        in the current candidate set raises ``ValueError``.
        """
        workspace = self.workspace
        predicate = self._PRIMARY_PREDICATE
        sample_cap = self._CONFLICT_SAMPLE_CAP

        async def _repair(
            connection: asyncpg.Connection,
        ) -> SourceConflictRepairResult:
            async with connection.transaction():
                rows = await connection.fetch(
                    "SELECT id FROM LIGHTRAG_DOC_STATUS "
                    f"WHERE workspace=$1 AND file_path=$2 AND {predicate} "
                    "ORDER BY id ASC FOR UPDATE",
                    workspace,
                    canonical_source_key,
                )
                candidates = sorted(str(r["id"]) for r in rows)
                count = len(candidates)
                fingerprint = self._conflict_fingerprint(candidates)
                if primary_doc_id not in candidates:
                    raise ValueError(
                        f"primary_doc_id {primary_doc_id!r} is not a current "
                        f"primary candidate for {canonical_source_key!r}"
                    )
                demoted = [d for d in candidates if d != primary_doc_id]
                if dry_run:
                    return SourceConflictRepairResult(
                        canonical_source_key=canonical_source_key,
                        primary_doc_id=primary_doc_id,
                        candidate_count=count,
                        fingerprint=fingerprint,
                        demoted_sample_doc_ids=tuple(demoted[:sample_cap]),
                        committed=False,
                    )
                if (
                    count != expected_candidate_count
                    or fingerprint != expected_candidate_fingerprint
                ):
                    raise SourceConflictRepairCASError(
                        f"[{workspace}] source-conflict repair CAS failed for "
                        f"{canonical_source_key!r}: candidate set changed "
                        f"(count {count} vs {expected_candidate_count})"
                    )
                if demoted:
                    # jsonb_set both keys, coalescing a NULL/missing metadata
                    # to '{}' first; the derived is_duplicate exclusion updates
                    # in the same transaction as the row rewrite.
                    await connection.execute(
                        "UPDATE LIGHTRAG_DOC_STATUS SET metadata = jsonb_set("
                        "jsonb_set(COALESCE(metadata, '{}'::jsonb), "
                        "'{is_duplicate}', 'true'::jsonb, true), "
                        "'{original_doc_id}', to_jsonb($3::text), true) "
                        "WHERE workspace=$1 AND id = ANY($2)",
                        workspace,
                        demoted,
                        primary_doc_id,
                    )
                return SourceConflictRepairResult(
                    canonical_source_key=canonical_source_key,
                    primary_doc_id=primary_doc_id,
                    candidate_count=count,
                    fingerprint=fingerprint,
                    demoted_sample_doc_ids=tuple(demoted[:sample_cap]),
                    committed=True,
                )

        return await self.db._run_with_retry(_repair)

    async def get_status_counts(self) -> dict[str, int]:
        """Get counts of documents in each status"""
        sql = """SELECT status as "status", COUNT(1) as "count"
                   FROM LIGHTRAG_DOC_STATUS
                  where workspace=$1 GROUP BY STATUS
                 """
        params = {"workspace": self.workspace}
        result = await self.db.query(sql, list(params.values()), True)
        counts = {}
        for doc in result:
            counts[doc["status"]] = doc["count"]
        return counts

    def _pg_doc_processing_status_from_row(
        self, element: dict[str, Any]
    ) -> DocProcessingStatus:
        """Normalise a raw doc_status DB row into a FULL DocProcessingStatus.

        Single source of the raw -> status construction shared by
        ``get_docs_by_statuses`` and the ``get_full_docs_by_ids`` hydration
        path (chunks_list / metadata JSON decode, timezone-normalised
        timestamps, file_path fallback). Raises ``KeyError``/``TypeError`` on a
        malformed row; the caller decides strict (raise) vs relaxed (skip).
        """
        chunks_list = element.get("chunks_list", [])
        if isinstance(chunks_list, str):
            try:
                chunks_list = json.loads(chunks_list)
            except json.JSONDecodeError:
                chunks_list = []

        metadata = element.get("metadata", {})
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {}
        if not isinstance(metadata, dict):
            metadata = {}

        file_path = element.get("file_path") or "no-file-path"

        return DocProcessingStatus(
            content_summary=element["content_summary"],
            content_length=element["content_length"],
            status=element["status"],
            created_at=self._format_datetime_with_timezone(element["created_at"]),
            updated_at=self._format_datetime_with_timezone(element["updated_at"]),
            chunks_count=element["chunks_count"],
            file_path=file_path,
            chunks_list=chunks_list,
            metadata=metadata,
            error_msg=element.get("error_msg"),
            track_id=element.get("track_id"),
            content_hash=element.get("content_hash"),
        )

    async def get_docs_by_statuses(
        self, statuses: list[DocStatus], strict: bool = False
    ) -> dict[str, DocProcessingStatus]:
        """Fetch documents matching any of the given statuses in a single query.

        Replaces multiple sequential/parallel per-status reads when the
        caller needs documents across several statuses (e.g. PROCESSING + FAILED + PENDING).
        Uses a single ANY($2) query instead of N separate round-trips.  Query
        errors always propagate; ``strict=True`` additionally raises on any row
        that cannot be converted (complete-or-raise scheduling contract, see
        base class).
        """
        if not statuses:
            return {}

        status_values = [s.value for s in statuses]
        sql = (
            "SELECT * FROM LIGHTRAG_DOC_STATUS WHERE workspace=$1 AND status = ANY($2)"
        )
        result = await self.db.query(
            sql, [self.workspace, status_values], multirows=True
        )

        docs: dict[str, DocProcessingStatus] = {}
        for element in result or []:
            try:
                docs[element["id"]] = self._pg_doc_processing_status_from_row(element)
            except (KeyError, TypeError) as e:
                doc_id_hint = element.get("id", "<unknown>") if element else "<unknown>"
                logger.error(
                    f"[{self.workspace}] Skipping document '{doc_id_hint}' — "
                    f"required field missing or wrong type while parsing DB row: {e!r}"
                )
                if strict:
                    raise
                continue

        return docs

    async def get_docs_by_track_id(
        self, track_id: str
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents with a specific track_id"""
        sql = "select * from LIGHTRAG_DOC_STATUS where workspace=$1 and track_id=$2"
        params = {"workspace": self.workspace, "track_id": track_id}
        result = await self.db.query(sql, list(params.values()), True)

        docs_by_track_id = {}
        for element in result or []:
            try:
                docs_by_track_id[element["id"]] = (
                    self._pg_doc_processing_status_from_row(element)
                )
            except (KeyError, TypeError) as e:
                # Relaxed skip-and-log, matching get_docs_by_statuses: this
                # path had no handler at all, so one row with a missing or
                # renamed column (schema drift after an upgrade/rollback)
                # aborted the listing for every sibling document sharing the
                # track_id.
                doc_id_hint = element.get("id", "<unknown>") if element else "<unknown>"
                logger.error(
                    f"[{self.workspace}] Skipping document '{doc_id_hint}' — "
                    f"required field missing or wrong type while parsing DB row: {e!r}"
                )
                continue

        return docs_by_track_id

    async def get_docs_paginated(
        self,
        status_filter: DocStatus | None = None,
        status_filters: list[DocStatus] | None = None,
        page: int = 1,
        page_size: int = 50,
        sort_field: str = "updated_at",
        sort_direction: str = "desc",
    ) -> tuple[list[tuple[str, DocProcessingStatus]], int]:
        """Get documents with pagination support

        Args:
            status_filter: Filter by document status, None for all statuses
            page: Page number (1-based)
            page_size: Number of documents per page (10-200)
            sort_field: Field to sort by ('created_at', 'updated_at', 'id')
            sort_direction: Sort direction ('asc' or 'desc')

        Returns:
            Tuple of (list of (doc_id, DocProcessingStatus) tuples, total_count)
        """
        start = time.perf_counter()
        status_filter_values = self.resolve_status_filter_values(
            status_filter=status_filter,
            status_filters=status_filters,
        )
        status_filter_value = status_filter.value if status_filter is not None else None

        performance_timing_log(
            "[%s] PGDocStatusStorage.get_docs_paginated start status_filter=%s page=%s page_size=%s sort_field=%s sort_direction=%s",
            self.workspace,
            status_filter_value,
            page,
            page_size,
            sort_field,
            sort_direction,
        )

        # Validate parameters
        if page < 1:
            page = 1
        if page_size < 10:
            page_size = 10
        elif page_size > 200:
            page_size = 200

        # Whitelist validation for sort_field to prevent SQL injection
        allowed_sort_fields = {"created_at", "updated_at", "id", "file_path"}
        if sort_field not in allowed_sort_fields:
            sort_field = "updated_at"

        # Whitelist validation for sort_direction to prevent SQL injection
        if sort_direction.lower() not in ["asc", "desc"]:
            sort_direction = "desc"
        else:
            sort_direction = sort_direction.lower()

        # Calculate offset
        offset = (page - 1) * page_size

        # Build parameterized query components
        params = {"workspace": self.workspace}
        param_count = 1

        # Build WHERE clause with parameterized query
        if status_filter_values is not None:
            param_count += 1
            where_clause = "WHERE workspace=$1 AND status = ANY($2)"
            params["status_filters"] = sorted(status_filter_values)
        else:
            where_clause = "WHERE workspace=$1"

        # Build ORDER BY clause using validated whitelist values.
        # NULLS LAST is applied in both the inner paged CTE and the outer query so
        # that the LIMIT/OFFSET slice boundary and the display order are identical.
        # Without it, DESC defaults to NULLS FIRST: nulls land on earlier pages but
        # are re-sorted to the end by the outer ORDER BY, dropping non-null rows.
        # The unique id breaks ties: documents written in one batch share a
        # timestamp, and LIMIT/OFFSET over a non-unique order is not stable
        # across pages, so pages would repeat some documents and skip others.
        direction = sort_direction.upper()
        tie_break = "" if sort_field == "id" else f", id {direction}"
        outer_tie_break = "" if sort_field == "id" else f", p.id {direction}"
        order_clause = f"ORDER BY {sort_field} {direction} NULLS LAST{tie_break}"

        # Two-CTE query: total count + page data in a single round-trip.
        #
        # COUNT(*) OVER () was replaced because when the LIMIT/OFFSET clause yields
        # no rows (out-of-range page), there are no result rows to carry the window
        # function value — so total_count would not appear in the output at all,
        # making it impossible to distinguish "0 matching documents" from "non-empty
        # result set, page is past the end".
        #
        # The LEFT JOIN pattern fixes this: the `total` CTE always produces exactly
        # one row (the aggregate count over the full WHERE clause), and the outer
        # LEFT JOIN emits that one row even when `paged` is empty.  Python then
        # skips rows where id IS NULL (the empty-page sentinel).
        #
        # chunks_list is intentionally excluded from the paged CTE SELECT list:
        # DocStatusResponse does not expose it, so transferring the full JSONB array
        # would be pure overhead.  The chunks_list=[] in the constructor below is
        # intentional — see the paged CTE column list above.
        params["limit"] = page_size
        params["offset"] = offset
        cte_sql = f"""
            WITH total AS (
                SELECT COUNT(*) AS _total_count
                FROM LIGHTRAG_DOC_STATUS
                {where_clause}
            ),
            paged AS (
                SELECT id, workspace, content_summary, content_length, chunks_count,
                       status, file_path, track_id, metadata, error_msg, content_hash,
                       created_at, updated_at
                FROM LIGHTRAG_DOC_STATUS
                {where_clause}
                {order_clause}
                LIMIT ${param_count + 1} OFFSET ${param_count + 2}
            )
            SELECT p.*, t._total_count
            FROM total t
            LEFT JOIN paged p ON true
            ORDER BY p.{sort_field} {direction} NULLS LAST{outer_tie_break}
        """
        query_timing_label = f"{self.workspace} PGDocStatusStorage.get_docs_paginated"
        result = await self.db.query(
            cte_sql,
            list(params.values()),
            True,
            timing_label=query_timing_label,
        )
        total_count = result[0]["_total_count"] if result else 0

        # Convert to (doc_id, DocProcessingStatus) tuples
        documents = []
        for element in result:
            if element["id"] is None:
                # Empty-page sentinel row from LEFT JOIN when paged has no rows.
                continue
            doc_id = element["id"]

            # Parse metadata JSON string back to dict
            metadata = element.get("metadata", {})
            if isinstance(metadata, str):
                try:
                    metadata = json.loads(metadata)
                except json.JSONDecodeError:
                    metadata = {}

            # Convert datetime objects to ISO format strings with timezone info
            created_at = self._format_datetime_with_timezone(element["created_at"])
            updated_at = self._format_datetime_with_timezone(element["updated_at"])

            doc_status = DocProcessingStatus(
                content_summary=element["content_summary"],
                content_length=element["content_length"],
                status=element["status"],
                created_at=created_at,
                updated_at=updated_at,
                chunks_count=element["chunks_count"],
                file_path=element["file_path"],
                chunks_list=[],  # not fetched: unused by pagination response
                track_id=element.get("track_id"),
                metadata=metadata,
                error_msg=element.get("error_msg"),
                content_hash=element.get("content_hash"),
            )
            documents.append((doc_id, doc_status))

        elapsed = time.perf_counter() - start
        performance_timing_log(
            "[%s] PGDocStatusStorage.get_docs_paginated completed in %.4fs returned_rows=%s total_count=%s status_filter=%s page=%s page_size=%s sort_field=%s sort_direction=%s",
            self.workspace,
            elapsed,
            len(documents),
            total_count,
            status_filter_value,
            page,
            page_size,
            sort_field,
            sort_direction,
        )

        return documents, total_count

    async def get_all_status_counts(self) -> dict[str, int]:
        """Get counts of documents in each status for all documents

        Returns:
            Dictionary mapping status names to counts, including 'all' field
        """
        start = time.perf_counter()
        performance_timing_log(
            "[%s] PGDocStatusStorage.get_all_status_counts start", self.workspace
        )

        sql = """
            SELECT status, COUNT(*) as count
            FROM LIGHTRAG_DOC_STATUS
            WHERE workspace=$1
            GROUP BY status
        """
        params = {"workspace": self.workspace}
        query_timing_label = (
            f"{self.workspace} PGDocStatusStorage.get_all_status_counts"
        )
        result = await self.db.query(
            sql,
            list(params.values()),
            True,
            timing_label=query_timing_label,
        )

        counts = {}
        total_count = 0
        for row in result:
            counts[row["status"]] = row["count"]
            total_count += row["count"]

        # Add 'all' field with total count
        counts["all"] = total_count

        elapsed = time.perf_counter() - start
        performance_timing_log(
            "[%s] PGDocStatusStorage.get_all_status_counts completed in %.4fs counts=%s",
            self.workspace,
            elapsed,
            counts,
        )

        return counts

    async def index_done_callback(self) -> None:
        # PG handles persistence automatically
        pass

    async def is_empty(self) -> bool:
        """Check if the storage is empty for the current workspace and namespace

        Returns:
            bool: True if storage is empty, False otherwise
        """
        table_name = namespace_to_table_name(self.namespace)
        if not table_name:
            logger.error(
                f"[{self.workspace}] Unknown namespace for is_empty check: {self.namespace}"
            )
            return True

        sql = f"SELECT EXISTS(SELECT 1 FROM {table_name} WHERE workspace=$1 LIMIT 1) as has_data"

        try:
            result = await self.db.query(sql, [self.workspace])
            return not result.get("has_data", False) if result else True
        except Exception as e:
            logger.error(f"[{self.workspace}] Error checking if storage is empty: {e}")
            return True

    async def delete(self, ids: list[str]) -> None:
        """Delete specific records from storage by their IDs

        Args:
            ids (list[str]): List of document IDs to be deleted from storage

        Returns:
            None

        Raises:
            The database error, after logging it. Never swallow it: the
            document-deletion pipeline relies on the raise to keep the
            document's retry record instead of reporting a delete that did
            not happen.
        """
        if not ids:
            return
        if isinstance(ids, set):
            ids = list(ids)

        table_name = namespace_to_table_name(self.namespace)
        if not table_name:
            logger.error(
                f"[{self.workspace}] Unknown namespace for deletion: {self.namespace}"
            )
            return

        delete_sql = f"DELETE FROM {table_name} WHERE workspace=$1 AND id = ANY($2)"

        # Batch the id list so each statement's ANY($2) array stays bounded
        # (a non-positive cap disables batching). All batches run in ONE
        # transaction so a mid-delete failure rolls every batch back, preserving
        # the original single-statement all-or-nothing behaviour; _run_with_retry
        # re-runs the whole closure on transient errors (DELETE is idempotent).
        delete_batch_size = (
            self._max_delete_records_per_batch
            if self._max_delete_records_per_batch > 0
            else len(ids)
        )
        if len(ids) > delete_batch_size:
            logger.info(
                f"[{self.workspace}] {self.namespace} delete: {len(ids)} ids "
                f"split into batches (batch_size={delete_batch_size})"
            )

        async def _batch_delete(connection: asyncpg.Connection) -> None:
            async with connection.transaction():
                for i in range(0, len(ids), delete_batch_size):
                    await connection.execute(
                        delete_sql, self.workspace, ids[i : i + delete_batch_size]
                    )

        try:
            await self.db._run_with_retry(_batch_delete)
            logger.debug(
                f"[{self.workspace}] Successfully deleted {len(ids)} records from {self.namespace}"
            )
        except Exception as e:
            logger.error(
                f"[{self.workspace}] Error while deleting records from {self.namespace}: {e}"
            )
            raise

    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Update or insert document status

        Args:
            data: dictionary of document IDs and their status data
        """
        logger.debug(f"[{self.workspace}] Inserting {len(data)} to {self.namespace}")
        if not data:
            return

        timing_label = f"{self.workspace} PGDocStatusStorage.upsert"
        total_start = time.perf_counter()
        performance_timing_log(
            "[%s] start records=%s",
            timing_label,
            len(data),
        )

        # NOTE: content_hash uses COALESCE(NULLIF(...,''), existing) rather than
        # a straight EXCLUDED overwrite. This gives write-once-after-set
        # semantics: once a non-empty content_hash is recorded, subsequent
        # upserts that omit it (or pass '' / NULL) will NOT clear it. Required
        # because pipeline state transitions (e.g. processing -> processed)
        # reuse the existing DocProcessingStatus payload without re-supplying
        # the hash, while _persist_parsed_full_docs patches the hash in a
        # separate upsert.
        #
        # This is a deliberate behavioral divergence from JsonDocStatusStorage,
        # which overwrites unconditionally. No caller today wants to clear a
        # content_hash, so the divergence is invisible — but if that ever
        # changes, this guard must be revisited.
        sql = """insert into LIGHTRAG_DOC_STATUS(workspace,id,content_summary,content_length,chunks_count,status,file_path,chunks_list,track_id,metadata,error_msg,content_hash,created_at,updated_at)
                 values($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14)
                  on conflict(id,workspace) do update set
                  content_summary = EXCLUDED.content_summary,
                  content_length = EXCLUDED.content_length,
                  chunks_count = EXCLUDED.chunks_count,
                  status = EXCLUDED.status,
                  file_path = EXCLUDED.file_path,
                  chunks_list = EXCLUDED.chunks_list,
                  track_id = EXCLUDED.track_id,
                  metadata = EXCLUDED.metadata,
                  error_msg = EXCLUDED.error_msg,
                  content_hash = COALESCE(
                      NULLIF(EXCLUDED.content_hash, ''),
                      LIGHTRAG_DOC_STATUS.content_hash
                  ),
                  created_at = EXCLUDED.created_at,
                  updated_at = EXCLUDED.updated_at"""

        # Tuple order must match SQL: (workspace, id, content_summary, content_length,
        #   chunks_count, status, file_path, chunks_list, track_id, metadata,
        #   error_msg, content_hash, created_at, updated_at)
        batch: list[tuple] = []
        skipped: list[str] = []
        batch_build_start = time.perf_counter()
        for i, (k, v) in enumerate(data.items(), start=1):
            try:
                batch.append(
                    (
                        self.workspace,
                        k,
                        v["content_summary"],
                        v["content_length"],
                        v.get("chunks_count", -1),
                        v["status"],
                        v["file_path"],
                        json.dumps(v.get("chunks_list", [])),
                        v.get("track_id"),
                        json.dumps(v.get("metadata", {})),
                        v.get("error_msg"),
                        v.get("content_hash"),
                        _parse_doc_status_datetime(
                            v.get("created_at"),
                            f"[{self.workspace}] doc {k} created_at",
                        ),
                        _parse_doc_status_datetime(
                            v.get("updated_at"),
                            f"[{self.workspace}] doc {k} updated_at",
                        ),
                    )
                )
            except (KeyError, TypeError, ValueError) as e:
                logger.error(
                    f"[{self.workspace}] Skipping document '{k}' in batch upsert — "
                    f"invalid or missing field: {e!r}"
                )
                skipped.append(k)
            await _cooperative_yield(i)

        if skipped:
            logger.warning(
                f"[{self.workspace}] {len(skipped)} document(s) skipped in batch upsert: {skipped}"
            )
        performance_timing_log(
            "[%s] batch validation/assembly completed in %.4fs valid_count=%s skipped_count=%s",
            timing_label,
            time.perf_counter() - batch_build_start,
            len(batch),
            len(skipped),
        )

        # Split into payload-byte / record-count bounded sub-batches, each its
        # own transaction (mirrors KV upsert / mongo_impl). ON CONFLICT makes
        # every chunk idempotent, so a mid-flush failure is safely retryable.
        batches = _chunk_by_budget(
            batch,
            _estimate_record_bytes,
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
        )
        num_batches = len(batches)
        log_prefix = f"[{self.workspace}] {self.namespace} upsert:"
        if num_batches > 1:
            logger.info(
                f"{log_prefix} split into {num_batches} batches "
                f"for {len(batch)} records"
            )
        for batch_index, (sub_batch, estimated_bytes) in enumerate(batches, start=1):
            if (
                len(sub_batch) == 1
                and self._max_upsert_payload_bytes > 0
                and estimated_bytes > self._max_upsert_payload_bytes
            ):
                logger.warning(
                    f"{log_prefix} single record estimated {estimated_bytes} "
                    f"bytes exceeds {self._max_upsert_payload_bytes}"
                )

            async def _batch_upsert(
                connection: asyncpg.Connection,
                _sql: str = sql,
                _data: list[tuple] = sub_batch,
                _batch_index: int = batch_index,
                _num_batches: int = num_batches,
            ) -> None:
                execute_start = time.perf_counter()
                async with connection.transaction():
                    await connection.executemany(_sql, _data)
                performance_timing_log(
                    "[%s] sub-batch %s/%s transaction + executemany completed in %.4fs batch_size=%s",
                    timing_label,
                    _batch_index,
                    _num_batches,
                    time.perf_counter() - execute_start,
                    len(_data),
                )

            await self.db._run_with_retry(_batch_upsert, timing_label=timing_label)
        logger.debug(
            f"[{self.workspace}] Batch upserted {len(batch)} records to {self.namespace}"
        )
        performance_timing_log(
            "[%s] total complete in %.4fs valid_count=%s skipped_count=%s",
            timing_label,
            time.perf_counter() - total_start,
            len(batch),
            len(skipped),
        )

    async def drop(self) -> dict[str, str]:
        """Drop the storage"""
        try:
            table_name = namespace_to_table_name(self.namespace)
            if not table_name:
                return {
                    "status": "error",
                    "message": f"Unknown namespace: {self.namespace}",
                }

            drop_sql = SQL_TEMPLATES["drop_specifiy_table_workspace"].format(
                table_name=table_name
            )
            await self.db.execute(drop_sql, {"workspace": self.workspace})
            return {"status": "success", "message": "data dropped"}
        except Exception as e:
            return {"status": "error", "message": str(e)}


class PGGraphQueryException(Exception):
    """Exception for the AGE queries."""

    def __init__(self, exception: Union[str, dict[str, Any]]) -> None:
        if isinstance(exception, dict):
            self.message = exception["message"] if "message" in exception else "unknown"
            self.details = exception["details"] if "details" in exception else "unknown"
            self.graph_name = exception.get("graph_name")
        else:
            self.message = exception
            self.details = "unknown"
            self.graph_name = None

    def get_message(self) -> str:
        return self.message

    def get_details(self) -> Any:
        return self.details


class PGGraphEdgeWriteLostError(PGGraphQueryException):
    """Raised when an edge upsert completed without writing an edge.

    The AGE upsert Cypher is ``MATCH (source) ... MATCH (target) ... CREATE``:
    if either endpoint is absent the whole pattern fails to match, the statement
    succeeds with zero rows, and the relation is dropped on the floor. Every
    in-tree caller creates its endpoints first (``merge_nodes_and_edges``,
    ``ainsert_custom_kg``, the graph-edit flows in ``utils_graph``), so this can
    only fire on a real defect or a concurrent endpoint deletion — cases where a
    silent drop is far worse than an error.

    Attributes:
        source_node_id / target_node_id: the endpoints of the lost edge.
        missing_endpoints: the endpoint ids found absent, when identifiable.
    """

    def __init__(
        self,
        graph_name: str,
        source_node_id: str,
        target_node_id: str,
        missing_endpoints: Sequence[str] = (),
    ) -> None:
        self.source_node_id = source_node_id
        self.target_node_id = target_node_id
        self.missing_endpoints = tuple(missing_endpoints)
        if self.missing_endpoints:
            details = "missing endpoint node(s): " + ", ".join(
                f"`{node_id}`" for node_id in self.missing_endpoints
            )
        else:
            details = (
                "both endpoints appear to exist; the edge write was most likely "
                "lost to a concurrent endpoint deletion"
            )
        message = (
            f"PostgreSQL AGE: edge `{source_node_id}`-`{target_node_id}` was not "
            f"written to graph {graph_name} ({details})"
        )
        super().__init__(
            {"message": message, "details": details, "graph_name": graph_name}
        )
        # PGGraphQueryException does not populate Exception.args, which would
        # make str(exc) empty in logs and test output.
        self.args = (message,)


# The labels PGGraphStorage creates plus AGE's default parents. A missing table
# under one of these names is a real error, never the dangling-label defect.
_AGE_REAL_LABEL_TABLES: frozenset[str] = frozenset(
    {"base", "DIRECTED", "_ag_label_vertex", "_ag_label_edge"}
)


def _is_age_dangling_label_error(cause: BaseException, graph_name: str | None) -> bool:
    """Return True when ``cause`` is the Apache AGE label-cache dangling pointer error.

    Rules:
    - Known Apache AGE 1.7.x defect: ``_label_name`` returns a pointer into the
      backend-local label cache, which a cache invalidation can free while the
      vertex properties are detoasted. ``SET`` then opens ``<graph>.<garbage>``.
    - Retried as a mitigation only; the real fix belongs upstream in AGE. It does
      not mean LightRAG's graph or data is corrupted.
    - Matches only a missing relation inside ``graph_name``'s schema that is not
      one of ``_AGE_REAL_LABEL_TABLES``: as ``UndefinedTableError`` (SQLSTATE
      42P01), or as the ``UnicodeDecodeError`` asyncpg raises when the garbage is
      not valid UTF-8. Anything else, or no ``graph_name``, returns False.
    """
    if not graph_name:
        return False
    prefix = f'relation "{graph_name}.'
    suffix = '" does not exist'

    if isinstance(cause, UnicodeDecodeError):
        blob = cause.object
        if not isinstance(blob, bytes):
            return False
        return prefix.encode("utf-8") in blob and suffix.encode("utf-8") in blob

    if isinstance(cause, asyncpg.exceptions.UndefinedTableError):
        msg = str(cause)
        label_start = msg.find(prefix)
        if label_start == -1:
            return False
        label_start += len(prefix)
        label_end = msg.find(suffix, label_start)
        if label_end == -1:
            return False
        return msg[label_start:label_end] not in _AGE_REAL_LABEL_TABLES

    return False


def _is_transient_graph_write_error(exc: BaseException) -> bool:
    """Return True when a PGGraphQueryException wraps a transient write-time error.

    The inner _run_with_retry already handles connection-level transient errors
    (pool reset, TCP failures, etc.).  This predicate covers query-level transient
    errors that survive the connection layer and surface as PGGraphQueryException:
    deadlocks, serialization conflicts, lock-acquisition timeouts, and the Apache
    AGE label-cache dangling pointer error (``_is_age_dangling_label_error``).

    The dangling-label match needs the graph name, so a write path that wraps its
    error must put ``"graph_name": self.graph_name`` into the PGGraphQueryException
    dict; without it the error is not retried.
    """
    if not isinstance(exc, PGGraphQueryException):
        return False
    cause = exc.__cause__
    if cause is None:
        return False
    if isinstance(
        cause,
        (
            asyncpg.exceptions.DeadlockDetectedError,
            asyncpg.exceptions.SerializationError,
            asyncpg.exceptions.LockNotAvailableError,
            asyncpg.exceptions.QueryCanceledError,
        ),
    ):
        return True
    return _is_age_dangling_label_error(cause, getattr(exc, "graph_name", None))


# Transaction-scoped advisory lock that serialises concurrent upserts of the
# *same logical edge* (single-row ``upsert_edge``). Keyed on
# (graph_name, ordered (src, tgt)) so {A,B}/{B,A} collide while the same pair in
# a different graph/workspace does not. It is the DB-level last line of defense
# for the busy-check race on the graph-edit endpoints (see
# document_routes.check_pipeline_busy_or_raise): two concurrent writers could
# otherwise both pass the OPTIONAL MATCH and both CREATE, leaving duplicate
# DIRECTED rows.
_EDGE_ADVISORY_LOCK_SQL = (
    "SELECT pg_advisory_xact_lock("
    "  hashtextextended("
    "    $1::text || E'\\x01' ||"
    "    LEAST($2::text, $3::text) || E'\\x01' || GREATEST($2::text, $3::text),"
    "    0"
    "  )"
    ")"
)

# Graph-wide advisory locks keyed on the whole graph ($1 = graph_name), used so
# the edge *batch* path conflicts with concurrent single-edge writers without
# taking one lock per edge.
#
#   * EXCLUSIVE (batch): one ``pg_advisory_xact_lock`` per chunk -- a single
#     advisory lock regardless of edge count, so it can't pile up to the chunk
#     size or exhaust the shared lock table. It serialises a bulk edge write
#     against the graph as one unit.
#   * SHARED (single): every single ``upsert_edge`` also takes
#     ``pg_advisory_xact_lock_shared`` on the same key. Shared/shared is
#     compatible, so concurrent single-edge writes on *different* edges do not
#     serialise (pipeline concurrency preserved); shared/exclusive conflicts, so
#     a batch and any single-edge writer on the same graph cannot interleave
#     their OPTIONAL MATCH/DELETE/CREATE and create duplicate DIRECTED rows.
#
# The shared graph lock does NOT serialise two single writers of the *same*
# edge (shared/shared is compatible) -- that is what the per-edge
# ``_EDGE_ADVISORY_LOCK_SQL`` is for; the two cover different races.
_GRAPH_ADVISORY_LOCK_SQL = "SELECT pg_advisory_xact_lock(hashtextextended($1::text, 0))"
_GRAPH_ADVISORY_LOCK_SHARED_SQL = (
    "SELECT pg_advisory_xact_lock_shared(hashtextextended($1::text, 0))"
)


@final
@dataclass
class PGGraphStorage(BaseGraphStorage):
    def __post_init__(self):
        validate_workspace(self.workspace)
        # Graph name will be dynamically generated in initialize() based on workspace
        self.db: PostgreSQLDB | None = None
        # Chunk-level batching limits for the batch upsert / remove paths. The
        # payload budget bounds the Cypher text inlined per chunk and the
        # transaction / advisory-lock duration; the record caps bound the chunk
        # size. Shared with the KV/Vector/DocStatus knobs.
        (
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
            self._max_delete_records_per_batch,
        ) = _resolve_pg_batch_limits()

    def _get_unclipped_graph_name(self) -> str:
        """workspace_namespace reduced to [A-Za-z0-9_], or the namespace alone
        for an empty or "default" workspace. AGE may reject it as a graph name.
        """
        workspace = self.workspace
        namespace = self.namespace

        if workspace and workspace.strip() and workspace.strip().lower() != "default":
            # Ensure names comply with PostgreSQL identifier specifications
            safe_workspace = re.sub(r"[^a-zA-Z0-9_]", "_", workspace.strip())
            safe_namespace = re.sub(r"[^a-zA-Z0-9_]", "_", namespace)
            return f"{safe_workspace}_{safe_namespace}"
        else:
            # When the workspace is "default", use the namespace directly (for backward compatibility with legacy implementations)
            return re.sub(r"[^a-zA-Z0-9_]", "_", namespace)

    def _get_workspace_graph_name(self) -> str:
        """
        Generate graph name based on workspace and namespace for data isolation.
        Rules:
        - If workspace is empty or "default": graph_name = namespace
        - If workspace has other value: graph_name = workspace_namespace
        - If that is not a valid AGE graph name (over 63 bytes, or starting
          with a digit): graph_name = ws_<hash of workspace_namespace>_namespace.
          For a long workspace that has no such graph yet, initialize() keeps
          an existing graph that AGE 1.5 or earlier created under the clipped
          name instead; see _get_legacy_clipped_graph_name().

        Args:
            None

        Returns:
            str: The graph name for the current workspace
        """
        graph_name = self._get_unclipped_graph_name()
        if _is_valid_age_graph_name(graph_name):
            return graph_name
        # Hash rather than clip, so two long workspaces sharing a 63-byte prefix
        # get separate graphs.
        name_hash = hashlib.md5(graph_name.encode("utf-8")).hexdigest()
        safe_namespace = re.sub(r"[^a-zA-Z0-9_]", "_", self.namespace)
        return f"ws_{name_hash[:12]}_{safe_namespace}"

    def _get_legacy_clipped_graph_name(self) -> str | None:
        """The graph name AGE 1.5 or earlier used for a workspace too long for AGE.

        Up to AGE 1.5, create_graph(), create_vlabel() and cypher() all take the
        graph name as `name`, which PostgreSQL clips to 63 bytes, so such a
        workspace worked and may hold data under the clipped name. Returns None
        when the name fits, or starts with a digit (never usable on any AGE).
        """
        graph_name = self._get_unclipped_graph_name()
        if (
            len(graph_name.encode("utf-8")) <= _PG_NAME_MAX_BYTES
            or graph_name[:1].isdigit()
        ):
            return None
        return graph_name[:_PG_NAME_MAX_BYTES]

    @staticmethod
    def _normalize_node_id(node_id: str) -> str:
        """
        Normalize node ID to ensure special characters are properly handled in Cypher queries.

        Used by write paths that still embed entity IDs in Cypher strings
        (delete_node, remove_nodes, remove_edges).  The upsert paths now use
        parameterized Cypher instead.

        Within a Cypher double-quoted string the only recognised escape
        sequences are ``\\"`` and ``\\\\``.  We also strip null bytes which
        could truncate the string in some PostgreSQL/AGE code paths.

        Args:
            node_id: The original node ID

        Returns:
            Normalized node ID suitable for embedding in a Cypher double-quoted string
        """
        # Strip null bytes that could truncate the string
        normalized_id = node_id.replace("\x00", "")
        # Escape backslashes first (order matters)
        normalized_id = normalized_id.replace("\\", "\\\\")
        # Escape double quotes
        normalized_id = normalized_id.replace('"', '\\"')
        return normalized_id

    async def initialize(self):
        policy = (
            getattr(self.db, "auto_migrate", True)
            if self.db is not None
            else ClientManager.get_config(self.global_config.get("vector_storage"))[
                "auto_migrate"
            ]
        )
        if policy is False:
            raise PostgresSchemaProvisioningError(
                "POSTGRES_AUTO_MIGRATE=false does not support AGE-based PGGraphStorage. "
                "Use PGTableGraphStorage or enable administrative automatic migrations. "
                "See docs/PostgreSQLNoDDL.md."
            )
        async with get_data_init_lock():
            if self.db is None:
                self.db = await ClientManager.get_client(
                    vector_storage=self.global_config.get("vector_storage")
                )

            # Implement workspace priority: PostgreSQLDB.workspace > self.workspace > "default"
            if self.db.workspace:
                # Use PostgreSQLDB's workspace (highest priority)
                logger.info(
                    f"Using PG_WORKSPACE environment variable: '{self.db.workspace}' (overriding '{self.workspace}/{self.namespace}')"
                )
                self.workspace = self.db.workspace
            elif hasattr(self, "workspace") and self.workspace:
                # Use storage class's workspace (medium priority)
                pass
            else:
                # Use "default" for compatibility (lowest priority)
                self.workspace = "default"

            # Dynamically generate graph name based on workspace
            self.graph_name = self._get_workspace_graph_name()

            # Create AGE extension and configure graph environment once at initialization
            # Use _run_with_retry so transient connection errors are retried and pool=None
            # is handled safely (unlike a bare pool.acquire() call).
            async def _do_configure_age_extension(
                connection: asyncpg.Connection,
            ) -> None:
                await PostgreSQLDB.configure_age_extension(connection)

            await self.db._run_with_retry(_do_configure_age_extension)

            # A workspace too long for AGE has two candidate graphs: the hashed
            # one and the clipped one AGE 1.5 or earlier used. This must run
            # before the first with_age=True call below, which has
            # PostgreSQLDB._ensure_age_graph() create self.graph_name.
            #
            # - Hashed graph already set up: stay on it. This code only creates
            #   it when no clipped graph existed, so a clipped graph that shows
            #   up later (an older release run against this database, by this
            #   workspace or one sharing its 63-byte prefix) must not take over.
            #   Accepted residue: anything that older release wrote stays in
            #   the clipped graph, unused; the warning names both graphs.
            # - Otherwise an existing clipped graph is the legacy data: keep it.
            # - Neither: a new graph gets the hashed name.
            legacy_graph_name = self._get_legacy_clipped_graph_name()
            if legacy_graph_name:
                rows = await self.db.query(
                    _INITIALIZED_GRAPHS_LOOKUP,
                    [[self.graph_name, legacy_graph_name]],
                    multirows=True,
                )
                initialized = {row["name"] for row in rows or []}
                if self.graph_name in initialized:
                    if legacy_graph_name in initialized:
                        logger.warning(
                            f"[{self.workspace}] Using the AGE graph '{self.graph_name}'. "
                            f"The graph '{legacy_graph_name}' also exists and is not used: "
                            "it was created by an older LightRAG release for this workspace "
                            "or for one whose graph name has the same first 63 bytes."
                        )
                elif legacy_graph_name in initialized:
                    logger.warning(
                        f"[{self.workspace}] Using the existing AGE graph '{legacy_graph_name}', "
                        "whose name PostgreSQL clipped to 63 bytes. It may be shared with "
                        "any other workspace whose graph name has the same first 63 bytes."
                    )
                    self.graph_name = legacy_graph_name

            # Log the graph initialization for debugging
            logger.info(
                f"[{self.workspace}] PostgreSQL Graph initialized: graph_name='{self.graph_name}'"
            )

            # Only create the labels that are actually missing. create_vlabel /
            # create_elabel have no IF NOT EXISTS form, so calling them for an
            # existing label makes PostgreSQL log an ERROR on every startup
            # with_age=True here also guarantees the graph
            # itself exists before we read its labels.
            existing_labels = await self.db.query(
                "SELECT l.name::text AS name "
                "FROM ag_catalog.ag_label l "
                "JOIN ag_catalog.ag_graph g ON l.graph = g.graphid "
                f"WHERE g.name = left($1, {_PG_NAME_MAX_BYTES})::name",
                [self.graph_name],
                multirows=True,
                with_age=True,
                graph_name=self.graph_name,
            )
            present_labels = {row["name"] for row in existing_labels or []}

            # Execute each statement separately and ignore errors.
            #
            # create_graph() is deliberately absent: every statement below runs
            # with with_age=True, and the first one to do so has already had
            # PostgreSQLDB._ensure_age_graph() create the graph. Repeating it
            # here would only add one more "graph already exists" line to the
            # PostgreSQL log.
            #
            # The index statements carry IF NOT EXISTS for the same reason: a
            # plain CREATE INDEX on an existing index is an ERROR the server
            # logs before the client can ignore it, while IF NOT EXISTS
            # downgrades it to a NOTICE that never reaches the log.
            queries: list[tuple[str, str | None]] = [
                *(
                    [(f"SELECT create_vlabel('{self.graph_name}', 'base');", None)]
                    if "base" not in present_labels
                    else []
                ),
                *(
                    [(f"SELECT create_elabel('{self.graph_name}', 'DIRECTED');", None)]
                    if "DIRECTED" not in present_labels
                    else []
                ),
                # f'CREATE INDEX CONCURRENTLY IF NOT EXISTS vertex_p_idx ON {self.graph_name}."_ag_label_vertex" (id)',
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS vertex_idx_node_id ON {self.graph_name}."_ag_label_vertex" (ag_catalog.agtype_access_operator(properties, \'"entity_id"\'::agtype))',
                    "vertex_idx_node_id",
                ),
                # f'CREATE INDEX CONCURRENTLY IF NOT EXISTS edge_p_idx ON {self.graph_name}."_ag_label_edge" (id)',
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS edge_sid_idx ON {self.graph_name}."_ag_label_edge" (start_id)',
                    "edge_sid_idx",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS edge_eid_idx ON {self.graph_name}."_ag_label_edge" (end_id)',
                    "edge_eid_idx",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS edge_seid_idx ON {self.graph_name}."_ag_label_edge" (start_id,end_id)',
                    "edge_seid_idx",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS directed_p_idx ON {self.graph_name}."DIRECTED" (id)',
                    "directed_p_idx",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS directed_eid_idx ON {self.graph_name}."DIRECTED" (end_id)',
                    "directed_eid_idx",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS directed_sid_idx ON {self.graph_name}."DIRECTED" (start_id)',
                    "directed_sid_idx",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS directed_seid_idx ON {self.graph_name}."DIRECTED" (start_id,end_id)',
                    "directed_seid_idx",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS entity_p_idx ON {self.graph_name}."base" (id)',
                    "entity_p_idx",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS entity_idx_node_id ON {self.graph_name}."base" (ag_catalog.agtype_access_operator(properties, \'"entity_id"\'::agtype))',
                    "entity_idx_node_id",
                ),
                (
                    f'CREATE INDEX CONCURRENTLY IF NOT EXISTS entity_node_id_gin_idx ON {self.graph_name}."base" using gin(properties)',
                    "entity_node_id_gin_idx",
                ),
                (
                    f'ALTER TABLE {self.graph_name}."DIRECTED" CLUSTER ON directed_sid_idx',
                    None,
                ),
            ]

            for query, index_name in queries:
                await self._execute_age_init_ddl(query, index_name=index_name)

    _AGE_INIT_DDL_MAX_RETRIES: ClassVar[int] = 6

    @staticmethod
    def _is_retryable_age_init_ddl_error(exc: Exception) -> bool:
        """Return True for concurrent PostgreSQL catalog/index DDL conflicts.

        - ``DeadlockDetectedError``: parallel ``CREATE INDEX CONCURRENTLY``
          statements on the same AGE table deadlock on
          ``ShareUpdateExclusiveLock`` vs ``ShareLock`` on virtual transaction.
        - ``InternalServerError("tuple concurrently updated")``: parallel
          ``ALTER TABLE ... CLUSTER ON`` or concurrent index catalog updates
          modifying the same ``pg_index``/``pg_class`` tuple under
          ``ShareUpdateExclusiveLock``.
        """
        if isinstance(exc, asyncpg.exceptions.DeadlockDetectedError):
            return True
        if (
            isinstance(exc, asyncpg.exceptions.InternalServerError)
            and "tuple concurrently updated" in str(exc).lower()
        ):
            return True
        return False

    async def _execute_age_init_ddl(
        self, query: str, *, index_name: str | None = None
    ) -> None:
        """Run one AGE initialization DDL statement, recovering from concurrent conflicts.

        When multiple server instances initialize the same graph concurrently,
        parallel ``CREATE INDEX CONCURRENTLY`` statements can deadlock with
        ``DeadlockDetectedError`` (leaving behind an ``INVALID`` index stub),
        and concurrent catalog updates (such as ``ALTER TABLE ... CLUSTER ON``)
        can raise ``InternalServerError("tuple concurrently updated")``. On a
        retryable conflict we check ``pg_index.indisvalid``: a valid index
        built by a peer ends the retry immediately, while an ``INVALID`` stub
        is dropped before retrying so ``IF NOT EXISTS`` does not silently keep
        a broken index. Unrelated errors propagate untouched.
        """
        valid_sql = (
            "SELECT i.indisvalid AS valid "
            "FROM pg_index i "
            "JOIN pg_class c ON c.oid = i.indexrelid "
            "JOIN pg_namespace n ON n.oid = c.relnamespace "
            "WHERE n.nspname = $1 AND c.relname = $2"
        )
        for attempt in range(1, self._AGE_INIT_DDL_MAX_RETRIES + 1):
            try:
                # Use ignore_if_exists=True to silently ignore "already exists"
                # errors at the source, preventing log spam.
                await self.db.execute(
                    query,
                    upsert=True,
                    ignore_if_exists=True,
                    with_age=True,
                    graph_name=self.graph_name,
                )
                return
            except Exception as exc:
                if not self._is_retryable_age_init_ddl_error(exc):
                    raise
                if attempt >= self._AGE_INIT_DDL_MAX_RETRIES:
                    raise
                delay = random.uniform(0.05, 0.25) * attempt
                logger.warning(
                    f"[{self.workspace}] Concurrent DDL conflict during AGE graph "
                    f"init ({index_name or 'statement'}, {type(exc).__name__}, "
                    f"attempt {attempt}/{self._AGE_INIT_DDL_MAX_RETRIES}); "
                    f"retrying in {delay:.2f}s"
                )
                await asyncio.sleep(delay)
                if index_name is not None:
                    row = await self.db.query(
                        valid_sql,
                        [self.graph_name, index_name],
                        with_age=True,
                        graph_name=self.graph_name,
                    )
                    if row and row.get("valid"):
                        return
                    if row:
                        try:
                            await self.db.execute(
                                f'DROP INDEX CONCURRENTLY IF EXISTS {self.graph_name}."{index_name}"',
                                upsert=True,
                                ignore_if_exists=True,
                                with_age=True,
                                graph_name=self.graph_name,
                            )
                        except Exception as drop_exc:
                            if not self._is_retryable_age_init_ddl_error(drop_exc):
                                raise
                            # Peer is still holding a conflicting lock; let the
                            # next outer retry re-check and drop if needed.

    async def finalize(self):
        if self.db is not None:
            await ClientManager.release_client(self.db)
            self.db = None

    async def index_done_callback(self) -> None:
        # PG handles persistence automatically
        pass

    @staticmethod
    def _record_to_dict(record: asyncpg.Record) -> dict[str, Any]:
        """
        Convert a record returned from an age query to a dictionary

        Args:
            record (): a record from an age query result

        Returns:
            dict[str, Any]: a dictionary representation of the record where
                the dictionary key is the field name and the value is the
                value converted to a python type
        """

        @staticmethod
        def parse_agtype_string(agtype_str: str) -> tuple[str, str]:
            """
            Parse agtype string precisely, separating JSON content and type identifier

            Args:
                agtype_str: String like '{"json": "content"}::vertex'

            Returns:
                (json_content, type_identifier)
            """
            if not isinstance(agtype_str, str) or "::" not in agtype_str:
                return agtype_str, ""

            # Find the last :: from the right, which is the start of type identifier
            last_double_colon = agtype_str.rfind("::")

            if last_double_colon == -1:
                return agtype_str, ""

            # Separate JSON content and type identifier
            json_content = agtype_str[:last_double_colon]
            type_identifier = agtype_str[last_double_colon + 2 :]

            return json_content, type_identifier

        @staticmethod
        def safe_json_parse(json_str: str, context: str = "") -> dict:
            """
            Safe JSON parsing with simplified error logging
            """
            try:
                return json.loads(json_str)
            except json.JSONDecodeError as e:
                logger.error(f"JSON parsing failed ({context}): {e}")
                logger.error(f"Raw data (first 100 chars): {repr(json_str[:100])}")
                logger.error(f"Error position: line {e.lineno}, column {e.colno}")
                return None

        # result holder
        d = {}

        # prebuild a mapping of vertex_id to vertex mappings to be used
        # later to build edges
        vertices = {}

        # First pass: preprocess vertices
        for k in record.keys():
            v = record[k]
            if isinstance(v, str) and "::" in v:
                if v.startswith("[") and v.endswith("]"):
                    # Handle vertex arrays
                    json_content, type_id = parse_agtype_string(v)
                    if type_id == "vertex":
                        vertexes = safe_json_parse(
                            json_content, f"vertices array for {k}"
                        )
                        if vertexes:
                            for vertex in vertexes:
                                vertices[vertex["id"]] = vertex.get("properties")
                else:
                    # Handle single vertex
                    json_content, type_id = parse_agtype_string(v)
                    if type_id == "vertex":
                        vertex = safe_json_parse(json_content, f"single vertex for {k}")
                        if vertex:
                            vertices[vertex["id"]] = vertex.get("properties")

        # Second pass: process all fields
        for k in record.keys():
            v = record[k]
            if isinstance(v, str) and "::" in v:
                if v.startswith("[") and v.endswith("]"):
                    # Handle array types
                    json_content, type_id = parse_agtype_string(v)
                    if type_id in ["vertex", "edge"]:
                        parsed_data = safe_json_parse(
                            json_content, f"array {type_id} for field {k}"
                        )
                        d[k] = parsed_data if parsed_data is not None else None
                    else:
                        logger.warning(f"Unknown array type: {type_id}")
                        d[k] = None
                else:
                    # Handle single objects
                    json_content, type_id = parse_agtype_string(v)
                    if type_id in ["vertex", "edge"]:
                        parsed_data = safe_json_parse(
                            json_content, f"single {type_id} for field {k}"
                        )
                        d[k] = parsed_data if parsed_data is not None else None
                    else:
                        # May be other types of agtype data, keep as is
                        d[k] = v
            else:
                d[k] = v  # Keep as string

        return d

    @staticmethod
    def _format_properties(
        properties: dict[str, Any], _id: Union[str, None] = None
    ) -> str:
        """
        Convert a dictionary of properties to a string representation that
        can be used in a cypher query insert/merge statement.

        Args:
            properties (dict[str,str]): a dictionary containing node/edge properties
            _id (Union[str, None]): the id of the node or None if none exists

        Returns:
            str: the properties dictionary as a properly formatted string
        """
        props = []
        # Wrap property keys in backticks and escape embedded backticks to
        # preserve the Cypher structure when property names contain specials.
        for k, v in properties.items():
            safe_key = str(k).replace("`", "``")
            prop = f"`{safe_key}`: {json.dumps(v, ensure_ascii=False)}"
            props.append(prop)
        if _id is not None and "id" not in properties:
            props.append(
                f"id: {json.dumps(_id, ensure_ascii=False)}"
                if isinstance(_id, str)
                else f"id: {_id}"
            )
        return "{" + ", ".join(props) + "}"

    async def _query(
        self,
        query: str,
        readonly: bool = True,
        upsert: bool = False,
        params: dict[str, Any] | None = None,
        timing_label: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Query the graph by taking a cypher query, converting it to an
        age compatible query, executing it and converting the result

        Args:
            query (str): a cypher query to be executed
            readonly (bool): if True, uses db.query; if False, uses db.execute.
                Both paths support the ``params`` argument.
            upsert (bool): passed through to db.execute for write operations.
            params (dict | None): AGE agtype parameters for parameterized Cypher
                (e.g. ``{"params": json.dumps({"entity_id": "..."})}``).
                Honoured for both read and write paths.
            timing_label (str | None): optional label for performance logging.

        Returns:
            list[dict[str, Any]]: a list of dictionaries containing the result set
        """
        try:
            if readonly:
                data = await self.db.query(
                    query,
                    list(params.values()) if params else None,
                    multirows=True,
                    with_age=True,
                    graph_name=self.graph_name,
                    timing_label=timing_label,
                )
            else:
                age_execute_start = time.perf_counter()
                data = await self.db.execute(
                    query,
                    data=params,
                    upsert=upsert,
                    with_age=True,
                    graph_name=self.graph_name,
                    timing_label=timing_label,
                )
                if timing_label:
                    performance_timing_log(
                        "[%s] AGE execute completed in %.4fs",
                        timing_label,
                        time.perf_counter() - age_execute_start,
                    )

        except Exception as e:
            if timing_label and not readonly:
                performance_timing_log(
                    "[%s] AGE execute failed after %.4fs",
                    timing_label,
                    time.perf_counter() - age_execute_start,
                )
            raise PGGraphQueryException(
                {
                    "message": f"Error executing graph query: {query}",
                    "wrapped": query,
                    "detail": repr(e),
                    "error_type": e.__class__.__name__,
                    "graph_name": self.graph_name,
                }
            ) from e

        if data is None:
            result = []
        # decode records
        else:
            result = [self._record_to_dict(d) for d in data]

        return result

    async def has_node(self, node_id: str) -> bool:
        query = f"""
            SELECT EXISTS (
              SELECT 1
              FROM {self.graph_name}.base
              WHERE ag_catalog.agtype_access_operator(
                      VARIADIC ARRAY[properties, '"entity_id"'::agtype]
                    ) = (to_json($1::text)::text)::agtype
              LIMIT 1
            ) AS node_exists;
        """

        params = {"node_id": node_id}
        row = (await self._query(query, params=params))[0]
        return bool(row["node_exists"])

    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        query = f"""
            WITH a AS (
              SELECT id AS vid
              FROM {self.graph_name}.base
              WHERE ag_catalog.agtype_access_operator(
                      VARIADIC ARRAY[properties, '"entity_id"'::agtype]
                    ) = (to_json($1::text)::text)::agtype
            ),
            b AS (
              SELECT id AS vid
              FROM {self.graph_name}.base
              WHERE ag_catalog.agtype_access_operator(
                      VARIADIC ARRAY[properties, '"entity_id"'::agtype]
                    ) = (to_json($2::text)::text)::agtype
            )
            SELECT EXISTS (
              SELECT 1
              FROM {self.graph_name}."DIRECTED" d
              JOIN a ON d.start_id = a.vid
              JOIN b ON d.end_id   = b.vid
              LIMIT 1
            )
            OR EXISTS (
              SELECT 1
              FROM {self.graph_name}."DIRECTED" d
              JOIN a ON d.end_id   = a.vid
              JOIN b ON d.start_id = b.vid
              LIMIT 1
            ) AS edge_exists;
        """
        params = {
            "source_node_id": source_node_id,
            "target_node_id": target_node_id,
        }
        row = (await self._query(query, params=params))[0]
        return bool(row["edge_exists"])

    async def get_node(self, node_id: str) -> dict[str, str] | None:
        """Get node by its label identifier, return only node properties"""

        result = await self.get_nodes_batch(node_ids=[node_id])
        if result and node_id in result:
            return result[node_id]
        return None

    async def node_degree(self, node_id: str) -> int:
        result = await self.node_degrees_batch(node_ids=[node_id])
        if result and node_id in result:
            return result[node_id]
        return 0

    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        result = await self.edge_degrees_batch(edges=[(src_id, tgt_id)])
        if result and (src_id, tgt_id) in result:
            return result[(src_id, tgt_id)]
        return 0

    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> dict[str, str] | None:
        """Get edge properties between two nodes"""
        result = await self.get_edges_batch(
            [{"src": source_node_id, "tgt": target_node_id}]
        )
        if result and (source_node_id, target_node_id) in result:
            return result[(source_node_id, target_node_id)]
        return None

    async def get_node_edges(self, source_node_id: str) -> list[tuple[str, str]] | None:
        """
        Retrieves all edges (relationships) for a particular node identified by its label.

        Returns:
            A list of (source_id, connected_id) tuples, or None if the node does
            not exist — the BaseGraphStorage contract, as implemented by
            NetworkXStorage and PGOpsGraphStorage.
        """
        cypher_query = """MATCH (n:base {entity_id: $entity_id})
                      OPTIONAL MATCH (n)-[]-(connected:base)
                      RETURN n.entity_id AS source_id, connected.entity_id AS connected_id"""

        query = f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}::name, {_dollar_quote(cypher_query)}::cstring, $1::agtype) AS (source_id text, connected_id text)"
        pg_params = {
            "params": json.dumps({"entity_id": source_node_id}, ensure_ascii=False)
        }

        results = await self._query(query, params=pg_params)
        if not results:
            # The anchor MATCH produced no row at all, so no such node exists.
            # An existing node with no relations is NOT this case: the OPTIONAL
            # MATCH still yields exactly one row, with connected_id NULL, which
            # the loop below filters into an empty list. Returning [] here too
            # would collapse "node absent" into "node isolated" and diverge from
            # NetworkXStorage/PGOpsGraphStorage. No in-tree caller reads the
            # distinction today — they all guard with `if edges:` — so this
            # restores the declared contract rather than fixing a live caller;
            # collapsing the two here is what makes it unrecoverable for one
            # that needs it (an error, by contrast, must raise, never return
            # either value — see get_node_edges on the other backends).
            return None
        edges = []
        for record in results:
            source_id = record["source_id"]
            connected_id = record["connected_id"]

            if source_id and connected_id:
                edges.append((source_id, connected_id))

        return edges

    def _build_upsert_node_sql(
        self, node_id: str, node_data: dict[str, str]
    ) -> tuple[str, str]:
        """Build the (SQL, agtype params JSON) for a single node upsert.

        Shared by ``upsert_node`` (single statement) and ``upsert_nodes_batch``
        (chunk transaction) so the two paths cannot drift. Raises ValueError if
        ``entity_id`` is missing.

        AGE supports binding scalar values in Cypher parameters here, but not a
        bound agtype object on ``SET n += $props`` (verified on AGE 1.5.0), so
        the node ID is parameterized and the property map is inlined as a safely
        escaped literal.
        """
        if "entity_id" not in node_data:
            raise ValueError(
                "PostgreSQL: node properties must contain an 'entity_id' field"
            )
        node_props = {k: v for k, v in node_data.items() if k != "entity_id"}
        props_literal = self._format_properties(node_props)
        cypher_query = f"""MERGE (n:base {{entity_id: $entity_id}})
                     SET n += {props_literal}
                     RETURN n"""
        query = (
            f"SELECT * FROM cypher("
            f"{_dollar_quote(self.graph_name)}::name, "
            f"{_dollar_quote(cypher_query)}::cstring, "
            f"$1::agtype) AS (n agtype)"
        )
        params_json = json.dumps({"entity_id": node_id}, ensure_ascii=False)
        return query, params_json

    def _build_upsert_edge_sql(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> tuple[str, str]:
        """Build the (Cypher SQL, agtype params JSON) for a single edge upsert.

        Shared by ``upsert_edge`` and ``upsert_edges_batch``. The endpoint ids
        are parameterized; edge properties are inlined in the CREATE clause (the
        only reliable way to persist edge properties in AGE -- see
        ``upsert_edge`` for the full rationale).
        """
        props_literal = self._format_properties(edge_data) if edge_data else "{}"
        cypher_query = f"""MATCH (source:base {{entity_id: $src_id}})
                     WITH source
                     MATCH (target:base {{entity_id: $tgt_id}})
                     WITH source, target
                     OPTIONAL MATCH (source)-[old:DIRECTED]-(target)
                     DELETE old
                     WITH source, target
                     CREATE (source)-[r:DIRECTED {props_literal}]->(target)
                     RETURN r"""
        cypher_sql = (
            f"SELECT r FROM cypher("
            f"{_dollar_quote(self.graph_name)}::name, "
            f"{_dollar_quote(cypher_query)}::cstring, "
            f"$1::agtype) AS (r agtype)"
        )
        params_json = json.dumps(
            {"src_id": source_node_id, "tgt_id": target_node_id},
            ensure_ascii=False,
        )
        return cypher_sql, params_json

    def _build_endpoint_exists_sql(self) -> str:
        """SQL returning which of the given entity ids have a vertex in the graph.

        Diagnostic-only: used to name the culprit when an edge upsert wrote
        nothing. Plain SQL over the label table (same access-operator predicate
        as ``has_node``) so it can run on the caller's connection inside the
        already-open write transaction.
        """
        return f"""
            SELECT candidate.entity_id AS entity_id
            FROM unnest($1::text[]) AS candidate(entity_id)
            WHERE EXISTS (
                SELECT 1
                FROM {self.graph_name}.base v
                WHERE ag_catalog.agtype_access_operator(
                        VARIADIC ARRAY[v.properties, '"entity_id"'::agtype]
                      ) = (to_json(candidate.entity_id::text)::text)::agtype
            )
        """

    async def _build_edge_write_lost_error(
        self,
        connection: asyncpg.Connection,
        source_node_id: str,
        target_node_id: str,
    ) -> PGGraphEdgeWriteLostError:
        """Build the error for an edge upsert that returned no created edge.

        Probes both endpoints so the message names the one that is missing. The
        probe is best-effort: it runs on a connection whose transaction is about
        to be rolled back, so a failure there must not mask the real problem.
        """
        endpoints = list(dict.fromkeys((source_node_id, target_node_id)))
        missing: list[str] = []
        try:
            rows = await connection.fetch(self._build_endpoint_exists_sql(), endpoints)
            present = {row["entity_id"] for row in rows}
            missing = [node_id for node_id in endpoints if node_id not in present]
        except Exception as probe_error:  # pragma: no cover - diagnostics only
            logger.debug(
                f"[{self.workspace}] Could not probe edge endpoints for "
                f"`{source_node_id}`-`{target_node_id}`: {probe_error}"
            )
        return PGGraphEdgeWriteLostError(
            self.graph_name, source_node_id, target_node_id, missing
        )

    def _estimate_node_cypher_bytes(
        self, node_id: str, node_data: dict[str, str]
    ) -> int:
        """Estimate the inlined-Cypher byte size of one node upsert (for chunking)."""
        node_props = {k: v for k, v in node_data.items() if k != "entity_id"}
        return len((node_id + self._format_properties(node_props)).encode("utf-8"))

    def _estimate_edge_cypher_bytes(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> int:
        """Estimate the inlined-Cypher byte size of one edge upsert (for chunking)."""
        props_literal = self._format_properties(edge_data) if edge_data else "{}"
        return len((source_node_id + target_node_id + props_literal).encode("utf-8"))

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception(_is_transient_graph_write_error),
        reraise=True,
    )
    async def upsert_node(self, node_id: str, node_data: dict[str, str]) -> None:
        """
        Upsert a node in the Neo4j database.

        Caller contract:
            Not exposed as a public API and not meant for direct/concurrent use.
            The caller MUST guarantee single-writer-per-workspace
            (``pipeline_status`` idle) so no other writer races this node.

        Args:
            node_id: The unique identifier for the node (used as label)
            node_data: Dictionary of node properties
        """
        query, node_params_json = self._build_upsert_node_sql(node_id, node_data)
        pg_params = {"params": node_params_json}
        timing_label = f"{self.workspace} PGGraphStorage.upsert_node"
        total_start = time.perf_counter()
        performance_timing_log(
            "[%s] start node_id=%s",
            timing_label,
            node_id,
        )

        try:
            await self._query(
                query,
                readonly=False,
                upsert=True,
                params=pg_params,
                timing_label=timing_label,
            )
            performance_timing_log(
                "[%s] total complete in %.4fs node_id=%s",
                timing_label,
                time.perf_counter() - total_start,
                node_id,
            )

        except Exception:
            performance_timing_log(
                "[%s] total failed after %.4fs node_id=%s",
                timing_label,
                time.perf_counter() - total_start,
                node_id,
            )
            logger.error(
                f"[{self.workspace}] POSTGRES, upsert_node error on node_id: `{node_id}`"
            )
            raise

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception(_is_transient_graph_write_error),
        reraise=True,
    )
    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> None:
        """
        Upsert an edge and its properties between two nodes identified by their labels.

        Caller contract:
            Not exposed as a public API. Document-pipeline callers run under the
            single-writer gate, but the graph-edit endpoints
            (``/graph/relation/edit`` etc.) only best-effort-check
            ``pipeline_status`` (``check_pipeline_busy_or_raise``) and can race a
            pipeline write in the check-to-write window — so this path keeps the
            per-edge advisory lock below as the DB-level last line of defense.

        Args:
            source_node_id (str): Label of the source node (used as identifier)
            target_node_id (str): Label of the target node (used as identifier)
            edge_data (dict): dictionary of properties to set on the edge
        """
        # AGE does not support binding a full agtype map in ``SET r += $props``
        # (verified on AGE 1.5.0), and the inlined literal form ``SET r += {map}``
        # is also silently ignored for edges (though it works for nodes). Individual
        # ``SET r.key = value`` assignments run without error but also do not persist.
        # The only reliable way to write edge properties in AGE is to inline them
        # directly in a CREATE clause. We use OPTIONAL MATCH to delete any existing
        # edge first so the operation remains idempotent.
        #
        # Concurrency: OPTIONAL MATCH + DELETE + CREATE is not atomic against a
        # concurrent writer of the same pair (both could observe no edge and both
        # CREATE one, leaving duplicate DIRECTED rows). The graph-edit endpoints do
        # not hold the pipeline writer slot, so the transaction takes two
        # transaction-scoped advisory locks before the cypher upsert (AGE refuses
        # to plan a join against a cypher() containing CREATE, so the locks cannot
        # live in a CTE -- they are separate statements on the same connection):
        #   1. per-edge EXCLUSIVE lock keyed on (graph_name, ordered (src, tgt)) --
        #      serialises same-edge single-vs-single writers while letting
        #      different edges proceed concurrently (pipeline concurrency);
        #   2. graph-wide SHARED lock -- conflicts with the batch path's graph-wide
        #      EXCLUSIVE lock so a bulk upsert_edges_batch and a single edge write
        #      cannot interleave, without serialising single writers against each
        #      other (shared/shared is compatible).
        cypher_sql, params_json = self._build_upsert_edge_sql(
            source_node_id, target_node_id, edge_data
        )
        timing_label = f"{self.workspace} PGGraphStorage.upsert_edge"
        total_start = time.perf_counter()
        performance_timing_log(
            "[%s] start source_node_id=%s target_node_id=%s",
            timing_label,
            source_node_id,
            target_node_id,
        )

        async def _operation(connection: asyncpg.Connection) -> None:
            async with connection.transaction():
                await connection.execute(
                    _EDGE_ADVISORY_LOCK_SQL,
                    self.graph_name,
                    source_node_id,
                    target_node_id,
                )
                await connection.execute(
                    _GRAPH_ADVISORY_LOCK_SHARED_SQL, self.graph_name
                )
                # fetch(), not execute(): the Cypher RETURNs the created edge, so
                # an empty result set is the only signal that the endpoint MATCHes
                # failed and the edge was silently dropped (see
                # PGGraphEdgeWriteLostError). AGE reports no error for that.
                created = await connection.fetch(cypher_sql, params_json)
                if not created:
                    raise await self._build_edge_write_lost_error(
                        connection, source_node_id, target_node_id
                    )

        try:
            await self.db._run_with_retry(
                _operation,
                with_age=True,
                graph_name=self.graph_name,
                timing_label=timing_label,
            )
            performance_timing_log(
                "[%s] total complete in %.4fs source_node_id=%s target_node_id=%s",
                timing_label,
                time.perf_counter() - total_start,
                source_node_id,
                target_node_id,
            )

        except Exception as e:
            performance_timing_log(
                "[%s] total failed after %.4fs source_node_id=%s target_node_id=%s",
                timing_label,
                time.perf_counter() - total_start,
                source_node_id,
                target_node_id,
            )
            logger.error(
                f"[{self.workspace}] POSTGRES, upsert_edge error on edge: `{source_node_id}`-`{target_node_id}`"
            )
            # Re-raise as PGGraphQueryException so the outer @retry's
            # _is_transient_graph_write_error predicate can inspect __cause__ and
            # retry on DeadlockDetectedError / SerializationError /
            # LockNotAvailableError / QueryCanceledError /
            # Apache AGE label-cache dangling pointer errors (_is_age_dangling_label_error) —
            # mirrors what _query does for upsert_node and the rest of the AGE write paths.
            # Without this wrapping, query-level transient errors from connection.execute
            # would surface as raw asyncpg exceptions, fail isinstance() in the
            # predicate, and skip retries.
            if isinstance(e, PGGraphQueryException):
                raise
            raise PGGraphQueryException(
                {
                    "message": (
                        f"Error executing graph upsert_edge: "
                        f"`{source_node_id}`-`{target_node_id}`"
                    ),
                    "wrapped": cypher_sql,
                    "detail": repr(e),
                    "error_type": e.__class__.__name__,
                    "graph_name": self.graph_name,
                }
            ) from e

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception(_is_transient_graph_write_error),
        reraise=True,
    )
    async def _upsert_node_chunk(self, chunk: list[tuple[str, dict[str, str]]]) -> None:
        """Upsert one chunk of nodes in a single AGE transaction.

        Each node's MERGE runs as its own statement on one shared connection,
        all wrapped in a single transaction so a mid-chunk failure rolls the
        whole chunk back. ``_run_with_retry`` handles connection-level transient
        errors; the ``@retry`` here handles query-level ones (deadlock /
        serialization / lock) wrapped as PGGraphQueryException, mirroring
        ``upsert_node``. MERGE is idempotent, so a full-chunk replay is safe.
        """
        built = [
            self._build_upsert_node_sql(node_id, node_data)
            for node_id, node_data in chunk
        ]
        timing_label = f"{self.workspace} PGGraphStorage.upsert_nodes_batch"

        async def _operation(connection: asyncpg.Connection) -> None:
            async with connection.transaction():
                for query, params_json in built:
                    await connection.execute(query, params_json)

        try:
            await self.db._run_with_retry(
                _operation,
                with_age=True,
                graph_name=self.graph_name,
                timing_label=timing_label,
            )
        except Exception as e:
            if isinstance(e, PGGraphQueryException):
                raise
            raise PGGraphQueryException(
                {
                    "message": "Error executing graph upsert_nodes_batch chunk",
                    "wrapped": built[0][0] if built else "",
                    "detail": repr(e),
                    "error_type": e.__class__.__name__,
                    "graph_name": self.graph_name,
                }
            ) from e

    async def upsert_nodes_batch(self, nodes: list[tuple[str, dict[str, str]]]) -> None:
        """Batch insert/update multiple nodes in chunk-level transactions.

        AGE inlines properties in Cypher and has no parameterized UNWIND bulk
        upsert, so this keeps the per-node MERGE but groups nodes into
        payload/record-bounded chunks, each run in one transaction on a single
        shared connection -- removing the per-node connection-acquire /
        AGE-configure / transaction overhead of the old serial fallback.
        Deduplicating by node ID first preserves last-write-wins.

        Caller contract:
            Not exposed as a public API and not meant for direct/concurrent use.
            The caller MUST guarantee single-writer-per-workspace
            (``pipeline_status`` idle) so no other writer races these nodes.

        Args:
            nodes: List of (node_id, node_data) tuples.
        """
        if not nodes:
            return
        deduped_nodes: dict[str, dict[str, str]] = {}
        for node_id, node_data in nodes:
            deduped_nodes.pop(node_id, None)
            deduped_nodes[node_id] = node_data

        items = list(deduped_nodes.items())
        batches = _chunk_by_budget(
            items,
            lambda pair: self._estimate_node_cypher_bytes(pair[0], pair[1]),
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
        )
        if len(batches) > 1:
            logger.info(
                f"[{self.workspace}] {self.namespace} nodes: node upsert split "
                f"into {len(batches)} chunks for {len(items)} nodes"
            )
        for chunk, _estimated_bytes in batches:
            await self._upsert_node_chunk(chunk)

    async def has_nodes_batch(self, node_ids: list[str]) -> set[str]:
        """Check existence of multiple nodes using a single array-based SQL query.

        Args:
            node_ids: List of node IDs to check.

        Returns:
            Set of node_ids that exist in the graph.
        """
        if not node_ids:
            return set()
        result = await self.get_nodes_batch(node_ids)
        return set(result.keys())

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=4, max=10),
        retry=retry_if_exception(_is_transient_graph_write_error),
        reraise=True,
    )
    async def _upsert_edge_chunk(
        self, chunk: list[tuple[str, str, dict[str, str]]]
    ) -> None:
        """Upsert one chunk of edges in a single AGE transaction.

        Each edge runs its OPTIONAL MATCH + DELETE + CREATE as one statement, all
        wrapped in a single transaction. Instead of the single-row path's per-edge
        advisory lock (which would pile up to the chunk size), the chunk takes ONE
        graph-wide EXCLUSIVE ``_GRAPH_ADVISORY_LOCK_SQL`` at the top of the
        transaction -- a single advisory lock regardless of edge count. It
        conflicts with the graph-wide SHARED lock every single ``upsert_edge``
        takes, so a bulk edge write and any concurrent single-edge write on the
        same graph cannot interleave their OPTIONAL MATCH/DELETE/CREATE and create
        duplicate DIRECTED rows. Edges are also deduped within the chunk. Retry
        semantics mirror ``upsert_edge``: DELETE + CREATE is idempotent, so a
        full-chunk replay is safe.

        Like the single-edge path, each statement's returned edge is checked: an
        edge whose endpoints are absent matches nothing and would otherwise be
        dropped without an error. That raises and rolls the whole chunk back,
        which is the same all-or-nothing behaviour as any other mid-chunk failure.
        """
        built = [
            self._build_upsert_edge_sql(src, tgt, edge_data)
            for src, tgt, edge_data in chunk
        ]
        timing_label = f"{self.workspace} PGGraphStorage.upsert_edges_batch"

        async def _operation(connection: asyncpg.Connection) -> None:
            async with connection.transaction():
                await connection.execute(_GRAPH_ADVISORY_LOCK_SQL, self.graph_name)
                for (cypher_sql, params_json), (src, tgt, _edge_data) in zip(
                    built, chunk
                ):
                    created = await connection.fetch(cypher_sql, params_json)
                    if not created:
                        raise await self._build_edge_write_lost_error(
                            connection, src, tgt
                        )

        try:
            await self.db._run_with_retry(
                _operation,
                with_age=True,
                graph_name=self.graph_name,
                timing_label=timing_label,
            )
        except Exception as e:
            if isinstance(e, PGGraphQueryException):
                raise
            raise PGGraphQueryException(
                {
                    "message": "Error executing graph upsert_edges_batch chunk",
                    "wrapped": built[0][0] if built else "",
                    "detail": repr(e),
                    "error_type": e.__class__.__name__,
                    "graph_name": self.graph_name,
                }
            ) from e

    async def upsert_edges_batch(
        self, edges: list[tuple[str, str, dict[str, str]]]
    ) -> None:
        """Batch insert/update multiple edges in chunk-level transactions.

        AGE relationships are undirected, so reciprocal duplicates are deduped to
        the last update per endpoint pair. Edges are grouped into
        payload/record-bounded chunks, each run in one transaction -- removing
        the per-edge transaction / AGE-configure overhead of the old serial
        fallback. Iteration is in canonical (LEAST, GREATEST) order purely for
        deterministic dedup / reproducible replay. Each chunk takes one graph-wide
        advisory lock (see ``_upsert_edge_chunk``) rather than a lock per edge.

        Caller contract:
            Not exposed as a public API. The only in-tree caller
            (``ainsert_custom_kg``) holds a coarse keyed lock over every endpoint;
            the per-chunk graph-wide advisory lock is the DB-level backstop.

        Args:
            edges: List of (source_node_id, target_node_id, edge_data) tuples.
        """
        if not edges:
            return
        deduped_edges: dict[tuple[str, str], tuple[str, str, dict[str, str]]] = {}
        for src, tgt, edge_data in edges:
            edge_key = tuple(sorted((src, tgt)))
            deduped_edges.pop(edge_key, None)
            deduped_edges[edge_key] = (src, tgt, edge_data)

        ordered = [deduped_edges[key] for key in sorted(deduped_edges)]
        batches = _chunk_by_budget(
            ordered,
            lambda triple: self._estimate_edge_cypher_bytes(
                triple[0], triple[1], triple[2]
            ),
            self._max_upsert_payload_bytes,
            self._max_upsert_records_per_batch,
        )
        if len(batches) > 1:
            logger.info(
                f"[{self.workspace}] {self.namespace} edges: edge upsert split "
                f"into {len(batches)} chunks for {len(ordered)} edges"
            )
        for chunk, _estimated_bytes in batches:
            await self._upsert_edge_chunk(chunk)

    async def delete_node(self, node_id: str) -> None:
        """
        Delete a node from the graph.

        Caller contract:
            Not exposed as a public API and not meant for direct/concurrent use.
            The caller MUST guarantee single-writer-per-workspace
            (``pipeline_status`` idle) so no other writer races this delete.

        Args:
            node_id (str): The ID of the node to delete.
        """
        label = self._normalize_node_id(node_id)

        # Build Cypher query with dynamic dollar-quoting to handle entity_id containing $ sequences
        cypher_query = f"""MATCH (n:base {{entity_id: "{label}"}})
                     DETACH DELETE n"""

        query = f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}, {_dollar_quote(cypher_query)}) AS (n agtype)"

        try:
            await self._query(query, readonly=False)
        except Exception as e:
            logger.error(f"[{self.workspace}] Error during node deletion: {e}")
            raise

    async def remove_nodes(self, node_ids: list[str]) -> None:
        """Remove multiple nodes from the graph.

        Node ids are inlined into a Cypher ``IN [...]`` list, so the list is
        chunked by the delete record cap and the payload-byte budget to keep each
        statement's Cypher text bounded. All chunks run in ONE transaction so the
        removal stays all-or-nothing, matching the original single-statement
        behaviour.

        Args:
            node_ids (list[str]): A list of node IDs to remove.
        """
        if not node_ids:
            return
        node_ids_normalized = [self._normalize_node_id(node_id) for node_id in node_ids]
        batches = _chunk_by_budget(
            node_ids_normalized,
            lambda nid: len(nid.encode("utf-8")) + 4,  # quotes + ", " separator
            self._max_upsert_payload_bytes,
            self._max_delete_records_per_batch,
        )
        if len(batches) > 1:
            logger.info(
                f"[{self.workspace}] {self.namespace} nodes: node removal split "
                f"into {len(batches)} chunks for {len(node_ids_normalized)} nodes"
            )

        # Build Cypher with dynamic dollar-quoting to handle entity_id containing $ sequences
        queries: list[str] = []
        for chunk, _estimated_bytes in batches:
            node_id_list = ", ".join(f'"{nid}"' for nid in chunk)
            cypher_query = f"""MATCH (n:base)
                     WHERE n.entity_id IN [{node_id_list}]
                     DETACH DELETE n"""
            queries.append(
                f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}, {_dollar_quote(cypher_query)}) AS (n agtype)"
            )

        async def _operation(connection: asyncpg.Connection) -> None:
            async with connection.transaction():
                for query in queries:
                    await connection.execute(query)

        try:
            await self.db._run_with_retry(
                _operation, with_age=True, graph_name=self.graph_name
            )
        except Exception as e:
            logger.error(f"[{self.workspace}] Error during node removal: {e}")
            raise

    async def remove_edges(self, edges: list[tuple[str, str]]) -> None:
        """Remove multiple edges from the graph.

        Endpoint ids are inlined into Cypher, so the edge list is chunked by the
        delete record cap and the payload-byte budget. Each chunk runs in one
        transaction (the old path opened one transaction per edge), bounding both
        the Cypher text and the transaction duration per chunk.

        Args:
            edges (list[tuple[str, str]]): A list of edges to remove, where each edge is a tuple of (source_node_id, target_node_id).
        """
        if not edges:
            return
        normalized = [
            (self._normalize_node_id(src), self._normalize_node_id(tgt))
            for src, tgt in edges
        ]
        batches = _chunk_by_budget(
            normalized,
            lambda pair: (
                len(pair[0].encode("utf-8")) + len(pair[1].encode("utf-8")) + 8
            ),
            self._max_upsert_payload_bytes,
            self._max_delete_records_per_batch,
        )
        if len(batches) > 1:
            logger.info(
                f"[{self.workspace}] {self.namespace} edges: edge removal split "
                f"into {len(batches)} chunks for {len(normalized)} edges"
            )
        for chunk, _estimated_bytes in batches:
            # Build Cypher with dynamic dollar-quoting to handle entity_id containing $ sequences
            queries: list[str] = []
            for src_label, tgt_label in chunk:
                cypher_query = f"""MATCH (a:base {{entity_id: "{src_label}"}})-[r]-(b:base {{entity_id: "{tgt_label}"}})
                         DELETE r"""
                queries.append(
                    f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}, {_dollar_quote(cypher_query)}) AS (r agtype)"
                )

            async def _operation(
                connection: asyncpg.Connection, _queries: list[str] = queries
            ) -> None:
                async with connection.transaction():
                    for query in _queries:
                        await connection.execute(query)

            try:
                await self.db._run_with_retry(
                    _operation, with_age=True, graph_name=self.graph_name
                )
            except Exception as e:
                logger.error(f"[{self.workspace}] Error during edge deletion: {str(e)}")
                raise

    async def get_nodes_batch(
        self, node_ids: list[str], batch_size: int = 1000
    ) -> dict[str, dict]:
        """
        Retrieve multiple nodes in one query using UNWIND.

        Args:
            node_ids: List of node entity IDs to fetch.
            batch_size: Batch size for the query

        Returns:
            A dictionary mapping each node_id to its node data (or None if not found).
        """
        if not node_ids:
            return {}

        seen: set[str] = set()
        unique_ids: list[str] = []
        lookup: dict[str, str] = {}
        requested: set[str] = set()
        for nid in node_ids:
            if nid not in seen:
                seen.add(nid)
                unique_ids.append(nid)
            requested.add(nid)
            lookup[nid] = nid
            lookup[self._normalize_node_id(nid)] = nid

        # Build result dictionary
        nodes_dict = {}

        for i in range(0, len(unique_ids), batch_size):
            batch = unique_ids[i : i + batch_size]

            query = f"""
                WITH input(v, ord) AS (
                  SELECT v, ord
                  FROM unnest($1::text[]) WITH ORDINALITY AS t(v, ord)
                ),
                ids(node_id, ord) AS (
                  SELECT (to_json(v)::text)::agtype AS node_id, ord
                  FROM input
                )
                SELECT i.node_id::text AS node_id,
                       b.properties
                FROM {self.graph_name}.base AS b
                JOIN ids i
                  ON ag_catalog.agtype_access_operator(
                       VARIADIC ARRAY[b.properties, '"entity_id"'::agtype]
                     ) = i.node_id
                ORDER BY i.ord;
            """

            results = await self._query(query, params={"ids": batch})

            for result in results:
                if result["node_id"] and result["properties"]:
                    node_dict = result["properties"]

                    # Process string result, parse it to JSON dictionary
                    if isinstance(node_dict, str):
                        try:
                            node_dict = json.loads(node_dict)
                        except json.JSONDecodeError:
                            logger.warning(
                                f"[{self.workspace}] Failed to parse node string in batch: {node_dict}"
                            )

                    node_key = result["node_id"]
                    original_key = lookup.get(node_key)
                    if original_key is None:
                        logger.warning(
                            f"[{self.workspace}] Node {node_key} not found in lookup map"
                        )
                        original_key = node_key
                    if original_key in requested:
                        nodes_dict[original_key] = node_dict

        return nodes_dict

    async def node_degrees_batch(
        self, node_ids: list[str], batch_size: int = 500
    ) -> dict[str, int]:
        """
        Retrieve the degree for multiple nodes in a single query using UNWIND.
        Calculates the total degree by counting distinct relationships.
        Uses separate queries for outgoing and incoming edges.

        Args:
            node_ids: List of node labels (entity_id values) to look up.
            batch_size: Batch size for the query

        Returns:
            A dictionary mapping each node_id to its degree (total number of relationships).
            If a node is not found, its degree will be set to 0.
        """
        if not node_ids:
            return {}

        seen: set[str] = set()
        unique_ids: list[str] = []
        lookup: dict[str, str] = {}
        requested: set[str] = set()
        for nid in node_ids:
            if nid not in seen:
                seen.add(nid)
                unique_ids.append(nid)
            requested.add(nid)
            lookup[nid] = nid
            lookup[self._normalize_node_id(nid)] = nid

        out_degrees = {}
        in_degrees = {}

        for i in range(0, len(unique_ids), batch_size):
            batch = unique_ids[i : i + batch_size]

            query = f"""
                    WITH input(v, ord) AS (
                      SELECT v, ord
                      FROM unnest($1::text[]) WITH ORDINALITY AS t(v, ord)
                    ),
                    ids(node_id, ord) AS (
                      SELECT (to_json(v)::text)::agtype AS node_id, ord
                      FROM input
                    ),
                    vids AS (
                      SELECT b.id AS vid, i.node_id, i.ord
                      FROM {self.graph_name}.base AS b
                      JOIN ids i
                        ON ag_catalog.agtype_access_operator(
                             VARIADIC ARRAY[b.properties, '"entity_id"'::agtype]
                           ) = i.node_id
                    ),
                    deg_out AS (
                      SELECT d.start_id AS vid, COUNT(*)::bigint AS out_degree
                      FROM {self.graph_name}."DIRECTED" AS d
                      JOIN vids v ON v.vid = d.start_id
                      GROUP BY d.start_id
                    ),
                    deg_in AS (
                      SELECT d.end_id AS vid, COUNT(*)::bigint AS in_degree
                      FROM {self.graph_name}."DIRECTED" AS d
                      JOIN vids v ON v.vid = d.end_id
                      GROUP BY d.end_id
                    )
                    SELECT v.node_id::text AS node_id,
                           COALESCE(o.out_degree, 0) AS out_degree,
                           COALESCE(n.in_degree, 0)  AS in_degree
                    FROM vids v
                    LEFT JOIN deg_out o ON o.vid = v.vid
                    LEFT JOIN deg_in  n ON n.vid = v.vid
                    ORDER BY v.ord;
                """

            combined_results = await self._query(query, params={"ids": batch})

            for row in combined_results:
                node_id = row["node_id"]
                if not node_id:
                    continue
                node_key = node_id
                original_key = lookup.get(node_key)
                if original_key is None:
                    logger.warning(
                        f"[{self.workspace}] Node {node_key} not found in lookup map"
                    )
                    original_key = node_key
                if original_key in requested:
                    out_degrees[original_key] = int(row.get("out_degree", 0) or 0)
                    in_degrees[original_key] = int(row.get("in_degree", 0) or 0)

        degrees_dict = {}
        for node_id in node_ids:
            out_degree = out_degrees.get(node_id, 0)
            in_degree = in_degrees.get(node_id, 0)
            degrees_dict[node_id] = out_degree + in_degree

        return degrees_dict

    async def edge_degrees_batch(
        self, edges: list[tuple[str, str]]
    ) -> dict[tuple[str, str], int]:
        """
        Calculate the combined degree for each edge (sum of the source and target node degrees)
        in batch using the already implemented node_degrees_batch.

        Args:
            edges: List of (source_node_id, target_node_id) tuples

        Returns:
            Dictionary mapping edge tuples to their combined degrees
        """
        if not edges:
            return {}

        # Use node_degrees_batch to get all node degrees efficiently
        all_nodes = set()
        for src, tgt in edges:
            all_nodes.add(src)
            all_nodes.add(tgt)

        node_degrees = await self.node_degrees_batch(list(all_nodes))

        # Calculate edge degrees
        edge_degrees_dict = {}
        for src, tgt in edges:
            src_degree = node_degrees.get(src, 0)
            tgt_degree = node_degrees.get(tgt, 0)
            edge_degrees_dict[(src, tgt)] = src_degree + tgt_degree

        return edge_degrees_dict

    async def get_edges_batch(
        self, pairs: list[dict[str, str]], batch_size: int = 500
    ) -> dict[tuple[str, str], dict]:
        """
        Retrieve edge properties for multiple (src, tgt) pairs in one query.
        Get forward and backward edges separately and merge them before return

        Args:
            pairs: List of dictionaries, e.g. [{"src": "node1", "tgt": "node2"}, ...]
            batch_size: Batch size for the query

        Returns:
            A dictionary mapping (src, tgt) tuples to their edge properties.
        """
        if not pairs:
            return {}

        seen = set()
        uniq_pairs: list[dict[str, str]] = []
        for p in pairs:
            s = self._normalize_node_id(p["src"])
            t = self._normalize_node_id(p["tgt"])
            key = (s, t)
            if s and t and key not in seen:
                seen.add(key)
                uniq_pairs.append(p)

        edges_dict: dict[tuple[str, str], dict] = {}

        for i in range(0, len(uniq_pairs), batch_size):
            batch = uniq_pairs[i : i + batch_size]

            pairs = [{"src": p["src"], "tgt": p["tgt"]} for p in batch]

            forward_cypher = """
                         UNWIND $pairs AS p
                         WITH p.src AS src_eid, p.tgt AS tgt_eid
                         MATCH (a:base {entity_id: src_eid})
                         MATCH (b:base {entity_id: tgt_eid})
                         MATCH (a)-[r]->(b)
                         RETURN src_eid AS source, tgt_eid AS target, properties(r) AS edge_properties"""
            backward_cypher = """
                         UNWIND $pairs AS p
                         WITH p.src AS src_eid, p.tgt AS tgt_eid
                         MATCH (a:base {entity_id: src_eid})
                         MATCH (b:base {entity_id: tgt_eid})
                         MATCH (a)<-[r]-(b)
                         RETURN src_eid AS source, tgt_eid AS target, properties(r) AS edge_properties"""

            sql_fwd = f"""
            SELECT * FROM cypher({_dollar_quote(self.graph_name)}::name,
                                 {_dollar_quote(forward_cypher)}::cstring,
                                 $1::agtype)
              AS (source text, target text, edge_properties agtype)
            """

            sql_bwd = f"""
            SELECT * FROM cypher({_dollar_quote(self.graph_name)}::name,
                                 {_dollar_quote(backward_cypher)}::cstring,
                                 $1::agtype)
              AS (source text, target text, edge_properties agtype)
            """

            pg_params = {"params": json.dumps({"pairs": pairs}, ensure_ascii=False)}

            forward_results = await self._query(sql_fwd, params=pg_params)
            backward_results = await self._query(sql_bwd, params=pg_params)

            for result in forward_results:
                if result["source"] and result["target"] and result["edge_properties"]:
                    edge_props = result["edge_properties"]

                    # Process string result, parse it to JSON dictionary
                    if isinstance(edge_props, str):
                        try:
                            edge_props = json.loads(edge_props)
                        except json.JSONDecodeError:
                            logger.warning(
                                f"[{self.workspace}]Failed to parse edge properties string: {edge_props}"
                            )
                            continue

                    edges_dict[(result["source"], result["target"])] = edge_props

            for result in backward_results:
                if result["source"] and result["target"] and result["edge_properties"]:
                    edge_props = result["edge_properties"]

                    # Process string result, parse it to JSON dictionary
                    if isinstance(edge_props, str):
                        try:
                            edge_props = json.loads(edge_props)
                        except json.JSONDecodeError:
                            logger.warning(
                                f"[{self.workspace}] Failed to parse edge properties string: {edge_props}"
                            )
                            continue

                    edges_dict[(result["source"], result["target"])] = edge_props

        return edges_dict

    async def get_nodes_edges_batch(
        self, node_ids: list[str], batch_size: int = 500
    ) -> dict[str, list[tuple[str, str]]]:
        """
        Get all edges (both outgoing and incoming) for multiple nodes in a single batch operation.

        Args:
            node_ids: List of node IDs to get edges for
            batch_size: Batch size for the query

        Returns:
            Dictionary mapping node IDs to lists of (source, target) edge tuples
        """
        if not node_ids:
            return {}

        seen = set()
        unique_ids: list[str] = []
        for nid in node_ids:
            if nid and nid not in seen:
                seen.add(nid)
                unique_ids.append(nid)

        edges_norm: dict[str, list[tuple[str, str]]] = {n: [] for n in unique_ids}

        for i in range(0, len(unique_ids), batch_size):
            batch = unique_ids[i : i + batch_size]
            pg_params = {"params": json.dumps({"node_ids": batch}, ensure_ascii=False)}

            outgoing_cypher = """UNWIND $node_ids AS node_id
                         MATCH (n:base {entity_id: node_id})
                         OPTIONAL MATCH (n:base)-[]->(connected:base)
                         RETURN node_id, connected.entity_id AS connected_id"""

            incoming_cypher = """UNWIND $node_ids AS node_id
                         MATCH (n:base {entity_id: node_id})
                         OPTIONAL MATCH (n:base)<-[]-(connected:base)
                         RETURN node_id, connected.entity_id AS connected_id"""

            outgoing_query = f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}::name, {_dollar_quote(outgoing_cypher)}::cstring, $1::agtype) AS (node_id text, connected_id text)"
            incoming_query = f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}::name, {_dollar_quote(incoming_cypher)}::cstring, $1::agtype) AS (node_id text, connected_id text)"

            outgoing_results = await self._query(outgoing_query, params=pg_params)
            incoming_results = await self._query(incoming_query, params=pg_params)

            for result in outgoing_results:
                if result["node_id"] and result["connected_id"]:
                    edges_norm[result["node_id"]].append(
                        (result["node_id"], result["connected_id"])
                    )

            for result in incoming_results:
                if result["node_id"] and result["connected_id"]:
                    # A self-loop satisfies BOTH directed matches above, so the
                    # outbound pass already listed it; appending here would
                    # report one edge as two. Same guard pgtable_impl,
                    # mongo_impl and opensearch_impl carry, and the rule stated
                    # on BaseGraphStorage.get_node_edges.
                    if result["connected_id"] == result["node_id"]:
                        continue
                    edges_norm[result["node_id"]].append(
                        (result["connected_id"], result["node_id"])
                    )

        out: dict[str, list[tuple[str, str]]] = {}
        for orig in node_ids:
            out[orig] = edges_norm.get(orig, [])

        return out

    async def get_all_labels(self) -> list[str]:
        """
        Get all labels(node IDs, entity names) in the graph.

        Returns:
            list[str]: A list of all labels in the graph.
        """
        query = (
            """SELECT * FROM cypher('%s', $$
                     MATCH (n:base)
                     WHERE n.entity_id IS NOT NULL
                     RETURN DISTINCT n.entity_id AS label
                     ORDER BY n.entity_id
                   $$) AS (label text)"""
            % self.graph_name
        )

        results = await self._query(query)
        labels = []
        for result in results:
            if result and isinstance(result, dict) and "label" in result:
                labels.append(result["label"])
        return labels

    async def iter_labels(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        offset = 0
        while True:
            query = """SELECT * FROM cypher('%s', $$
                     MATCH (n:base)
                     WHERE n.entity_id IS NOT NULL
                     RETURN DISTINCT n.entity_id AS label
                     ORDER BY n.entity_id
                     SKIP %d LIMIT %d
                   $$) AS (label text)""" % (self.graph_name, offset, batch_size)
            results = await self._query(query)
            batch = [
                result["label"]
                for result in results
                if result and isinstance(result, dict) and "label" in result
            ]
            if not batch:
                break
            yield batch
            offset += len(batch)

    async def _bfs_subgraph(
        self, node_label: str, max_depth: int, max_nodes: int
    ) -> KnowledgeGraph:
        """
        Implements a true breadth-first search algorithm for subgraph retrieval.
        This method is used as a fallback when the standard Cypher query is too slow
        or when we need to guarantee BFS ordering.

        Args:
            node_label: Label of the starting node
            max_depth: Maximum depth of the subgraph
            max_nodes: Maximum number of nodes to return

        Returns:
            KnowledgeGraph object containing nodes and edges
        """
        from collections import deque

        result = KnowledgeGraph()
        visited_nodes = set()
        visited_node_ids = set()
        visited_edges = set()
        visited_edge_pairs = set()

        # Get starting node data
        label = self._normalize_node_id(node_label)

        # Build Cypher query with dynamic dollar-quoting to handle entity_id containing $ sequences
        # NOTE: id(n) is deliberately not selected here. AGE >= 1.8.0 returns
        # graphid from id(), which cannot be cast to bigint in the column
        # definition list ("cannot cast type graphid to bigint"). The internal
        # id is read from the returned vertex below, so selecting it separately
        # was redundant anyway.
        cypher_query = f"""MATCH (n:base {{entity_id: "{label}"}})
                    RETURN n"""

        query = f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}, {_dollar_quote(cypher_query)}) AS (n agtype)"

        node_result = await self._query(query)
        if not node_result or not node_result[0].get("n"):
            return result

        # Create initial KnowledgeGraphNode
        start_node_data = node_result[0]["n"]
        entity_id = start_node_data["properties"]["entity_id"]
        internal_id = str(start_node_data["id"])

        start_node = KnowledgeGraphNode(
            id=internal_id,
            labels=[entity_id],
            properties=start_node_data["properties"],
        )

        # Initialize BFS queue, each element is a tuple of (node, depth)
        queue = deque([(start_node, 0)])

        visited_nodes.add(entity_id)
        visited_node_ids.add(internal_id)
        result.nodes.append(start_node)

        result.is_truncated = False

        # BFS search main loop
        while queue:
            # Get all nodes at the current depth
            current_level_nodes = []
            current_depth = None

            # Determine current depth
            if queue:
                current_depth = queue[0][1]

            # Extract all nodes at current depth from the queue
            while queue and queue[0][1] == current_depth:
                node, depth = queue.popleft()
                if depth > max_depth:
                    continue
                current_level_nodes.append(node)

            if not current_level_nodes:
                continue

            # Check depth limit
            if current_depth > max_depth:
                continue

            # Prepare node IDs list
            node_ids = [node.labels[0] for node in current_level_nodes]
            formatted_ids = ", ".join(
                [f'"{self._normalize_node_id(node_id)}"' for node_id in node_ids]
            )

            # Build Cypher queries with dynamic dollar-quoting to handle entity_id containing $ sequences
            # NOTE: id() results are declared agtype, not bigint. AGE >= 1.8.0
            # returns graphid from id(), which the column definition list
            # refuses to cast to bigint. agtype works on both 1.7.x and 1.8.x,
            # and the values are consumed via str() below either way.
            # current_internal_id is dropped entirely — it was never read.
            outgoing_cypher = f"""UNWIND [{formatted_ids}] AS node_id
                MATCH (n:base {{entity_id: node_id}})
                OPTIONAL MATCH (n)-[r]->(neighbor:base)
                RETURN node_id AS current_id,
                       id(neighbor) AS neighbor_internal_id,
                       neighbor.entity_id AS neighbor_id,
                       id(r) AS edge_id,
                       r,
                       neighbor,
                       true AS is_outgoing"""

            incoming_cypher = f"""UNWIND [{formatted_ids}] AS node_id
                MATCH (n:base {{entity_id: node_id}})
                OPTIONAL MATCH (n)<-[r]-(neighbor:base)
                RETURN node_id AS current_id,
                       id(neighbor) AS neighbor_internal_id,
                       neighbor.entity_id AS neighbor_id,
                       id(r) AS edge_id,
                       r,
                       neighbor,
                       false AS is_outgoing"""

            outgoing_query = f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}, {_dollar_quote(outgoing_cypher)}) AS (current_id text, neighbor_internal_id agtype, neighbor_id text, edge_id agtype, r agtype, neighbor agtype, is_outgoing bool)"

            incoming_query = f"SELECT * FROM cypher({_dollar_quote(self.graph_name)}, {_dollar_quote(incoming_cypher)}) AS (current_id text, neighbor_internal_id agtype, neighbor_id text, edge_id agtype, r agtype, neighbor agtype, is_outgoing bool)"

            # Execute queries
            outgoing_results = await self._query(outgoing_query)
            incoming_results = await self._query(incoming_query)

            # Combine results
            neighbors = outgoing_results + incoming_results

            # Create mapping from node ID to node object
            node_map = {node.labels[0]: node for node in current_level_nodes}

            # Process all results in a single loop
            for record in neighbors:
                if not record.get("neighbor") or not record.get("r"):
                    continue

                # Get current node information
                current_entity_id = record["current_id"]
                current_node = node_map[current_entity_id]

                # Get neighbor node information
                neighbor_entity_id = record["neighbor_id"]
                neighbor_internal_id = str(record["neighbor_internal_id"])
                is_outgoing = record["is_outgoing"]

                # Determine edge direction
                if is_outgoing:
                    source_id = current_node.id
                    target_id = neighbor_internal_id
                else:
                    source_id = neighbor_internal_id
                    target_id = current_node.id

                if not neighbor_entity_id:
                    continue

                # Get edge and node information
                b_node = record["neighbor"]
                rel = record["r"]
                edge_id = str(record["edge_id"])

                # Create neighbor node object
                neighbor_node = KnowledgeGraphNode(
                    id=neighbor_internal_id,
                    labels=[neighbor_entity_id],
                    properties=b_node["properties"],
                )

                # Sort entity_ids to ensure (A,B) and (B,A) are treated as the same edge
                sorted_pair = tuple(sorted([current_entity_id, neighbor_entity_id]))

                # Create edge object
                edge = KnowledgeGraphEdge(
                    id=edge_id,
                    type=rel["label"],
                    source=source_id,
                    target=target_id,
                    properties=rel["properties"],
                )

                if neighbor_internal_id in visited_node_ids:
                    # Add backward edge if neighbor node is already visited
                    if (
                        edge_id not in visited_edges
                        and sorted_pair not in visited_edge_pairs
                    ):
                        result.edges.append(edge)
                        visited_edges.add(edge_id)
                        visited_edge_pairs.add(sorted_pair)
                else:
                    if len(visited_node_ids) < max_nodes and current_depth < max_depth:
                        # Add new node to result and queue
                        result.nodes.append(neighbor_node)
                        visited_nodes.add(neighbor_entity_id)
                        visited_node_ids.add(neighbor_internal_id)

                        # Add node to queue with incremented depth
                        queue.append((neighbor_node, current_depth + 1))

                        # Add forward edge
                        if (
                            edge_id not in visited_edges
                            and sorted_pair not in visited_edge_pairs
                        ):
                            result.edges.append(edge)
                            visited_edges.add(edge_id)
                            visited_edge_pairs.add(sorted_pair)
                    else:
                        if current_depth < max_depth:
                            result.is_truncated = True

        return result

    async def get_knowledge_graph(
        self,
        node_label: str,
        max_depth: int = 3,
        max_nodes: int = None,
    ) -> KnowledgeGraph:
        """
        Retrieve a connected subgraph of nodes where the label includes the specified `node_label`.

        Args:
            node_label: Label of the starting node, * means all nodes
            max_depth: Maximum depth of the subgraph, Defaults to 3
            max_nodes: Maximum nodes to return, Defaults to global_config max_graph_nodes

        Returns:
            KnowledgeGraph object containing nodes and edges, with an is_truncated flag
            indicating whether the graph was truncated due to max_nodes limit
        """
        # Use global_config max_graph_nodes as default if max_nodes is None
        if max_nodes is None:
            max_nodes = self.global_config.get("max_graph_nodes", 1000)
        else:
            # Limit max_nodes to not exceed global_config max_graph_nodes
            max_nodes = min(max_nodes, self.global_config.get("max_graph_nodes", 1000))
        kg = KnowledgeGraph()

        # Handle wildcard query - get all nodes
        if node_label == "*":
            # First check total node count to determine if graph should be truncated
            count_query = f"""SELECT * FROM cypher('{self.graph_name}', $$
                    MATCH (n:base)
                    RETURN count(distinct n) AS total_nodes
                    $$) AS (total_nodes bigint)"""

            count_result = await self._query(count_query)
            total_nodes = count_result[0]["total_nodes"] if count_result else 0
            is_truncated = total_nodes > max_nodes

            # Get max_nodes with highest degrees using native SQL on AGE's
            # underlying tables (same pattern as get_popular_labels).
            # Degree is UNDIRECTED: count both start_id and end_id so a node
            # that is mostly an edge target is not under-ranked and dropped on
            # truncation. LEFT JOIN from the base vertex table + COALESCE keeps
            # isolated (degree-0) nodes, matching the previous OPTIONAL MATCH
            # behaviour when the graph is not truncated.
            #
            # KNOWN DEVIATION from the BaseGraphStorage tie-break, which is on
            # the label: this ranks on v.id, AGE's internal vertex id. Ordering
            # on the entity_id is what the contract asks for and it was measured
            # too expensive here. Selecting only v.id lets the vertex scan be
            # index-only (entity_p_idx); the label lives in `properties`, so
            # sorting on it forces a full heap read -- ~1.5x buffers and ~25%
            # wall clock on a 200k-vertex / 600k-edge graph. No index removes
            # that: the ORDER BY leads with an aggregate computed from the edge
            # table, so no index can supply the ordering, and a covering index
            # on (id, label) is not chosen even with enable_seqscan off.
            #
            # What that costs: v.id is an insertion counter, so this view is
            # stable for a given database but still varies with ingestion order
            # ACROSS databases holding the same graph. get_popular_labels on
            # this backend does order by label, so the entity picker and the
            # graph view can disagree at the same cutoff. Revisit if AGE ever
            # gains a cheap way to read entity_id without visiting the heap.
            query_nodes = f"""
                WITH node_degrees AS (
                    SELECT node_id, COUNT(*) AS degree
                    FROM (
                        SELECT start_id AS node_id FROM {self.graph_name}._ag_label_edge
                        UNION ALL
                        SELECT end_id AS node_id FROM {self.graph_name}._ag_label_edge
                    ) AS all_edges
                    GROUP BY node_id
                )
                SELECT v.id AS node_id, COALESCE(d.degree, 0) AS degree
                FROM {self.graph_name}.base v
                LEFT JOIN node_degrees d ON d.node_id = v.id
                ORDER BY degree DESC, v.id ASC
                LIMIT $1"""
            node_results = await self._query(query_nodes, params={"limit": max_nodes})

            node_ids = [str(result["node_id"]) for result in node_results]

            logger.info(
                f"[{self.workspace}] Total nodes: {total_nodes}, Selected nodes: {len(node_ids)}"
            )

            if node_ids:
                formatted_ids = ", ".join(node_ids)
                # Construct batch query for subgraph within max_nodes
                query = f"""SELECT * FROM cypher('{self.graph_name}', $$
                        WITH [{formatted_ids}] AS node_ids
                        MATCH (a)
                        WHERE id(a) IN node_ids
                        OPTIONAL MATCH (a)-[r]->(b)
                            WHERE id(b) IN node_ids
                        RETURN a, r, b
                    $$) AS (a AGTYPE, r AGTYPE, b AGTYPE)"""
                results = await self._query(query)

                # Process query results, deduplicate nodes and edges
                nodes_dict = {}
                edges_dict = {}
                for result in results:
                    # Process node a
                    if result.get("a") and isinstance(result["a"], dict):
                        node_a = result["a"]
                        node_id = str(node_a["id"])
                        if node_id not in nodes_dict and "properties" in node_a:
                            nodes_dict[node_id] = KnowledgeGraphNode(
                                id=node_id,
                                labels=[node_a["properties"]["entity_id"]],
                                properties=node_a["properties"],
                            )

                    # Process node b
                    if result.get("b") and isinstance(result["b"], dict):
                        node_b = result["b"]
                        node_id = str(node_b["id"])
                        if node_id not in nodes_dict and "properties" in node_b:
                            nodes_dict[node_id] = KnowledgeGraphNode(
                                id=node_id,
                                labels=[node_b["properties"]["entity_id"]],
                                properties=node_b["properties"],
                            )

                    # Process edge r
                    if result.get("r") and isinstance(result["r"], dict):
                        edge = result["r"]
                        edge_id = str(edge["id"])
                        if edge_id not in edges_dict:
                            edges_dict[edge_id] = KnowledgeGraphEdge(
                                id=edge_id,
                                type=edge["label"],
                                source=str(edge["start_id"]),
                                target=str(edge["end_id"]),
                                properties=edge["properties"],
                            )

                kg = KnowledgeGraph(
                    nodes=list(nodes_dict.values()),
                    edges=list(edges_dict.values()),
                    is_truncated=is_truncated,
                )
            else:
                # For single node query, use BFS algorithm
                kg = await self._bfs_subgraph(node_label, max_depth, max_nodes)

            logger.info(
                f"[{self.workspace}] Subgraph query successful | Node count: {len(kg.nodes)} | Edge count: {len(kg.edges)}"
            )
        else:
            # For non-wildcard queries, use the BFS algorithm
            kg = await self._bfs_subgraph(node_label, max_depth, max_nodes)
            logger.info(
                f"[{self.workspace}] Subgraph query for '{node_label}' successful | Node count: {len(kg.nodes)} | Edge count: {len(kg.edges)}"
            )

        return kg

    async def get_all_nodes(self) -> list[dict]:
        """Get all nodes in the graph.

        Returns:
            A list of all nodes, where each node is a dictionary of its properties
        """
        # Use native SQL to avoid Cypher wrapper overhead
        # Original: SELECT * FROM cypher(...) with MATCH (n:base)
        # Optimized: Direct table access for better performance
        query = f"""
            SELECT properties
            FROM {self.graph_name}.base
        """

        results = await self._query(query)
        nodes = []
        for result in results:
            if result.get("properties"):
                node_dict = result["properties"]

                # Process string result, parse it to JSON dictionary.
                # Complete-or-raise: enumeration feeds whole-graph consumers
                # (storage migration, VDB rebuild, KG integrity audit) that
                # treat the result as the full graph. Silently dropping an
                # unparsable node would let the audit certify its owning
                # document as contribution-free — a false recovery proof.
                if isinstance(node_dict, str):
                    try:
                        node_dict = json.loads(node_dict)
                    except json.JSONDecodeError as e:
                        raise PGGraphQueryException(
                            {
                                "message": f"Corrupt node properties in graph {self.graph_name}: {e}",
                                "details": node_dict[:200],
                            }
                        ) from e

                # Add node id (entity_id) to the dictionary for easier access
                node_dict["id"] = node_dict.get("entity_id")
                nodes.append(node_dict)
        return nodes

    async def get_all_edges(self) -> list[dict]:
        """Get all edges in the graph.

        Returns:
            A list of all edges, where each edge is a dictionary of its properties
            (If 2 directional edges exist between the same pair of nodes, deduplication must be handled by the caller)
        """
        # Use native SQL to avoid Cartesian product (N×N) in Cypher MATCH
        # Original Cypher: MATCH (a:base)-[r]-(b:base) creates ~50 billion row combinations
        # Optimized: Start from edges table, join to nodes only to get entity_id
        # Performance: O(E) instead of O(N²), ~50,000x faster for large graphs
        query = f"""
            SELECT DISTINCT
                (ag_catalog.agtype_access_operator(VARIADIC ARRAY[a.properties, '"entity_id"'::agtype]))::text AS source,
                (ag_catalog.agtype_access_operator(VARIADIC ARRAY[b.properties, '"entity_id"'::agtype]))::text AS target,
                r.properties
            FROM {self.graph_name}."DIRECTED" r
            JOIN {self.graph_name}.base a ON r.start_id = a.id
            JOIN {self.graph_name}.base b ON r.end_id = b.id
        """

        results = await self._query(query)
        edges = []
        for result in results:
            edge_properties = result["properties"]

            # Process string result, parse it to JSON dictionary.
            # Complete-or-raise, same as get_all_nodes: blanking the
            # properties would keep the edge row but silently drop its
            # source_id attribution, which whole-graph consumers (KG
            # integrity audit) rely on to attribute the edge to a document.
            if isinstance(edge_properties, str):
                try:
                    edge_properties = json.loads(edge_properties)
                except json.JSONDecodeError as e:
                    raise PGGraphQueryException(
                        {
                            "message": f"Corrupt edge properties in graph {self.graph_name}: {e}",
                            "details": edge_properties[:200],
                        }
                    ) from e

            edge_properties["source"] = result["source"]
            edge_properties["target"] = result["target"]
            edges.append(edge_properties)
        return edges

    async def iter_edges(self, batch_size: int):
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        offset = 0
        while True:
            query = f"""
                SELECT
                    (ag_catalog.agtype_access_operator(VARIADIC ARRAY[a.properties, '"entity_id"'::agtype]))::text AS source,
                    (ag_catalog.agtype_access_operator(VARIADIC ARRAY[b.properties, '"entity_id"'::agtype]))::text AS target,
                    r.properties
                FROM {self.graph_name}."DIRECTED" r
                JOIN {self.graph_name}.base a ON r.start_id = a.id
                JOIN {self.graph_name}.base b ON r.end_id = b.id
                ORDER BY r.id
                LIMIT {int(batch_size)} OFFSET {int(offset)}
            """
            results = await self._query(query)
            if not results:
                break
            batch: list[dict] = []
            for result in results:
                properties = result["properties"]
                if isinstance(properties, str):
                    try:
                        properties = json.loads(properties)
                    except json.JSONDecodeError as exc:
                        raise PGGraphQueryException(
                            {
                                "message": f"Corrupt edge properties in graph {self.graph_name}: {exc}",
                                "details": properties[:200],
                            }
                        ) from exc
                edge = dict(properties)
                edge["source"] = result["source"]
                edge["target"] = result["target"]
                batch.append(edge)
            yield batch
            offset += len(results)

    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        """Get popular labels by node degree (most connected entities) using native SQL for performance.

        Two phases, and the second one usually does not run. Phase 1 ranks the
        entities that HAVE edges, straight off the edge-derived degrees — the
        cheap plan, and on any graph with more than ``limit`` connected entities
        it fills every slot on its own. Only when it comes up short does phase 2
        top the result up from the isolated (degree-0) entities, which is
        exactly the case the original inner join got wrong by returning nothing
        at all for a graph whose entities carry no relations.

        Driving the whole ranking off the vertex table instead (one LEFT JOIN)
        would be simpler, but it forces a full vertex scan on every call — on a
        large graph, to produce a result phase 1 already had.
        """
        try:
            # Native SQL query to calculate node degrees directly from AGE's underlying tables
            # This is significantly faster than using the cypher() function wrapper.
            #
            # Self-loops count twice (start_id and end_id both contribute),
            # matching node_degree() and the other backends. COLLATE "C" makes
            # the tie-break a byte-order comparison so it matches Python's
            # code-point sort. The ranking columns live in a derived table
            # because ORDER BY cannot apply COLLATE to a bare output alias
            # (a sub-SELECT, not a CTE: CTEs are an optimization fence before
            # PostgreSQL 12).
            connected_query = f"""
            WITH node_degrees AS (
                SELECT
                    node_id,
                    COUNT(*) AS degree
                FROM (
                    SELECT start_id AS node_id FROM {self.graph_name}._ag_label_edge
                    UNION ALL
                    SELECT end_id AS node_id FROM {self.graph_name}._ag_label_edge
                ) AS all_edges
                GROUP BY node_id
            )
            SELECT label FROM (
                SELECT
                    (ag_catalog.agtype_access_operator(VARIADIC ARRAY[v.properties, '"entity_id"'::agtype]))::text AS label,
                    d.degree AS degree
                FROM
                    node_degrees d
                JOIN
                    {self.graph_name}._ag_label_vertex v ON d.node_id = v.id
                WHERE
                    ag_catalog.agtype_access_operator(VARIADIC ARRAY[v.properties, '"entity_id"'::agtype]) IS NOT NULL
            ) AS connected
            ORDER BY
                degree DESC,
                label COLLATE "C" ASC
            LIMIT $1;
            """
            results = await self._query(connected_query, params={"limit": limit})
            labels = [
                result["label"] for result in results if result and "label" in result
            ]

            if len(labels) < limit:
                # Phase 1 returned fewer than `limit`, and its aggregate is
                # exact, so the connected set is now known in full: every
                # remaining entity has no edge at all. Top up in label order,
                # bounded by the shortfall — never more than `limit` rows, so
                # even a sequential vertex scan stays cheap.
                isolated_query = f"""
                SELECT label FROM (
                    SELECT
                        (ag_catalog.agtype_access_operator(VARIADIC ARRAY[v.properties, '"entity_id"'::agtype]))::text AS label
                    FROM
                        {self.graph_name}._ag_label_vertex v
                    WHERE
                        ag_catalog.agtype_access_operator(VARIADIC ARRAY[v.properties, '"entity_id"'::agtype]) IS NOT NULL
                        AND NOT EXISTS (
                            SELECT 1 FROM {self.graph_name}._ag_label_edge e
                            WHERE e.start_id = v.id
                        )
                        AND NOT EXISTS (
                            SELECT 1 FROM {self.graph_name}._ag_label_edge e
                            WHERE e.end_id = v.id
                        )
                ) AS isolated
                ORDER BY
                    label COLLATE "C" ASC
                LIMIT $1;
                """
                isolated_results = await self._query(
                    isolated_query, params={"limit": limit - len(labels)}
                )
                labels.extend(
                    result["label"]
                    for result in isolated_results
                    if result and "label" in result
                )

            logger.debug(
                f"[{self.workspace}] Retrieved {len(labels)} popular labels (limit: {limit})"
            )
            return labels
        except Exception as e:
            # Raise, never return []: an empty list here is indistinguishable
            # from "the graph has no entities". /graph/label/popular already
            # turns an exception into a 500, so swallowing it handed the WebUI a
            # 200 with an empty entity picker while the database was down.
            logger.error(f"[{self.workspace}] Error getting popular labels: {str(e)}")
            raise

    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        """Search labels with fuzzy matching using native, parameterized SQL for performance and security."""
        query_lower = query.lower().strip()
        if not query_lower:
            return []

        try:
            # Scoring follows NetworkXStorage.search_labels: the +50
            # word-boundary bonus applies only to the contains branch, never
            # to an exact or prefix match.
            #
            # '%' and '_' are LIKE wildcards, so the query is escaped before it
            # goes into any pattern; otherwise "a_b" matches "axb", "50%"
            # matches every label starting with "50", and the "_query"
            # boundary probe matches any character before the query.
            # $2 is the raw lowercased query (compared with =, so it must not
            # carry LIKE escapes). ESCAPE uses an E'' literal so the backslash
            # is one character regardless of standard_conforming_strings.
            sql_query = f"""
            WITH ranked_labels AS (
                SELECT
                    (ag_catalog.agtype_access_operator(VARIADIC ARRAY[properties, '"entity_id"'::agtype]))::text AS label,
                    LOWER((ag_catalog.agtype_access_operator(VARIADIC ARRAY[properties, '"entity_id"'::agtype]))::text) AS label_lower
                FROM
                    {self.graph_name}._ag_label_vertex
                WHERE
                    ag_catalog.agtype_access_operator(VARIADIC ARRAY[properties, '"entity_id"'::agtype]) IS NOT NULL
                    AND LOWER((ag_catalog.agtype_access_operator(VARIADIC ARRAY[properties, '"entity_id"'::agtype]))::text) ILIKE $1 ESCAPE E'\\\\'
            )
            SELECT
                label
            FROM (
                SELECT
                    label,
                    CASE
                        WHEN label_lower = $2 THEN 1000
                        WHEN label_lower LIKE $3 ESCAPE E'\\\\' THEN 500
                        ELSE (100 - LENGTH(label))
                            + CASE
                                  WHEN label_lower LIKE $4 ESCAPE E'\\\\'
                                    OR label_lower LIKE $5 ESCAPE E'\\\\'
                                  THEN 50
                                  ELSE 0
                              END
                    END AS score
                FROM
                    ranked_labels
            ) AS scored_labels
            ORDER BY
                score DESC,
                label ASC
            LIMIT $6;
            """
            escaped = (
                query_lower.replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            params = (
                f"%{escaped}%",  # For the main ILIKE clause ($1)
                query_lower,  # For exact match ($2)
                f"{escaped}%",  # For prefix match ($3)
                f"% {escaped}%",  # For word boundary (space) ($4)
                rf"%\_{escaped}%",  # For word boundary (literal underscore) ($5)
                limit,  # For LIMIT ($6)
            )
            results = await self._query(sql_query, params=dict(enumerate(params, 1)))
            labels = [
                result["label"] for result in results if result and "label" in result
            ]

            logger.debug(
                f"[{self.workspace}] Search query '{query}' returned {len(labels)} results (limit: {limit})"
            )
            return labels
        except Exception as e:
            # Same reasoning as get_popular_labels: "no match" and "the query
            # failed" must not share a return value.
            logger.error(
                f"[{self.workspace}] Error searching labels with query '{query}': {str(e)}"
            )
            raise

    async def drop(self) -> dict[str, str]:
        """Drop the storage"""
        try:
            drop_query = f"""SELECT * FROM cypher('{self.graph_name}', $$
                            MATCH (n)
                            DETACH DELETE n
                            $$) AS (result agtype)"""

            await self._query(drop_query, readonly=False)
            return {
                "status": "success",
                "message": f"workspace '{self.workspace}' graph data dropped",
            }
        except Exception as e:
            logger.error(f"[{self.workspace}] Error dropping graph: {e}")
            return {"status": "error", "message": str(e)}


# Note: Order matters! More specific namespaces (e.g., "full_entities") must come before
# more general ones (e.g., "entities") because is_namespace() uses endswith() matching
NAMESPACE_TABLE_MAP = {
    NameSpace.KV_STORE_FULL_DOCS: "LIGHTRAG_DOC_FULL",
    NameSpace.KV_STORE_TEXT_CHUNKS: "LIGHTRAG_DOC_CHUNKS",
    NameSpace.KV_STORE_FULL_ENTITIES: "LIGHTRAG_FULL_ENTITIES",
    NameSpace.KV_STORE_FULL_RELATIONS: "LIGHTRAG_FULL_RELATIONS",
    NameSpace.KV_STORE_ENTITY_CHUNKS: "LIGHTRAG_ENTITY_CHUNKS",
    NameSpace.KV_STORE_RELATION_CHUNKS: "LIGHTRAG_RELATION_CHUNKS",
    NameSpace.KV_STORE_CHUNK_KG_REFS: "LIGHTRAG_CHUNK_KG_REFS",
    NameSpace.KV_STORE_LLM_RESPONSE_CACHE: "LIGHTRAG_LLM_CACHE",
    NameSpace.KV_STORE_CONFIG: "LIGHTRAG_CONFIG",
    NameSpace.VECTOR_STORE_CHUNKS: "LIGHTRAG_VDB_CHUNKS",
    NameSpace.VECTOR_STORE_ENTITIES: "LIGHTRAG_VDB_ENTITY",
    NameSpace.VECTOR_STORE_RELATIONSHIPS: "LIGHTRAG_VDB_RELATION",
    NameSpace.DOC_STATUS: "LIGHTRAG_DOC_STATUS",
}


def namespace_to_table_name(namespace: str) -> str:
    for k, v in NAMESPACE_TABLE_MAP.items():
        if is_namespace(namespace, k):
            return v


TABLES = {
    "LIGHTRAG_DOC_FULL": {
        "ddl": """CREATE TABLE LIGHTRAG_DOC_FULL (
                    id VARCHAR(255),
                    workspace VARCHAR(255),
                    doc_name VARCHAR(1024),
                    content TEXT,
                    meta JSONB,
                    sidecar_location TEXT NULL,
                    parse_format VARCHAR(32) NULL DEFAULT 'raw',
                    -- content_hash is TEXT (not VARCHAR(N)) so the column is
                    -- agnostic to the hash algorithm. Today's pipeline writes
                    -- 64-char SHA-256 hex; future algos (SHA-512, base64) do
                    -- not require a schema change.
                    content_hash TEXT NULL,
                    -- process_options is an opaque selector string emitted by
                    -- sanitize_process_options() (e.g. "Fi").
                    process_options TEXT NULL,
                    chunk_options JSONB NULL DEFAULT '{}'::jsonb,
                    parse_engine TEXT NULL,
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
	                CONSTRAINT LIGHTRAG_DOC_FULL_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_DOC_CHUNKS": {
        "ddl": """CREATE TABLE LIGHTRAG_DOC_CHUNKS (
                    id VARCHAR(255),
                    workspace VARCHAR(255),
                    full_doc_id VARCHAR(256),
                    chunk_order_index INTEGER,
                    tokens INTEGER,
                    content TEXT,
                    file_path TEXT NULL,
                    llm_cache_list JSONB NULL DEFAULT '[]'::jsonb,
                    heading JSONB NULL DEFAULT '{}'::jsonb,
                    sidecar JSONB NULL DEFAULT '{}'::jsonb,
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
	                CONSTRAINT LIGHTRAG_DOC_CHUNKS_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_VDB_CHUNKS": {
        "ddl": """CREATE TABLE LIGHTRAG_VDB_CHUNKS (
                    id VARCHAR(255),
                    workspace VARCHAR(255),
                    full_doc_id VARCHAR(256),
                    chunk_order_index INTEGER,
                    tokens INTEGER,
                    content TEXT,
                    content_vector VECTOR(dimension),
                    file_path TEXT NULL,
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
	                CONSTRAINT LIGHTRAG_VDB_CHUNKS_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_VDB_ENTITY": {
        "ddl": """CREATE TABLE LIGHTRAG_VDB_ENTITY (
                    id VARCHAR(255),
                    workspace VARCHAR(255),
                    entity_name VARCHAR(512),
                    content TEXT,
                    content_vector VECTOR(dimension),
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    chunk_ids VARCHAR(255)[] NULL,
                    file_path TEXT NULL,
	                CONSTRAINT LIGHTRAG_VDB_ENTITY_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_VDB_RELATION": {
        "ddl": """CREATE TABLE LIGHTRAG_VDB_RELATION (
                    id VARCHAR(255),
                    workspace VARCHAR(255),
                    source_id VARCHAR(512),
                    target_id VARCHAR(512),
                    content TEXT,
                    content_vector VECTOR(dimension),
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    chunk_ids VARCHAR(255)[] NULL,
                    file_path TEXT NULL,
	                CONSTRAINT LIGHTRAG_VDB_RELATION_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_LLM_CACHE": {
        "ddl": """CREATE TABLE LIGHTRAG_LLM_CACHE (
	                workspace varchar(255) NOT NULL,
	                id varchar(255) NOT NULL,
                    original_prompt TEXT,
                    return_value TEXT,
                    chunk_id VARCHAR(255) NULL,
                    cache_type VARCHAR(32),
                    queryparam JSONB NULL,
                    create_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
	                CONSTRAINT LIGHTRAG_LLM_CACHE_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    # The configuration store. ``workspace`` here is NOT a workspace: it is a
    # fixed partition constant (``CONFIG_CONTAINER_TAG``) that gives the table
    # the same shape as every other one. The workspace a row is ABOUT is a
    # field inside ``value``, and ``id`` is TEXT because it carries that
    # workspace name too -- which is what keeps two deployments sharing one
    # database on disjoint rows. See docs/design/ConfigurationStorageContract.md.
    "LIGHTRAG_CONFIG": {
        "ddl": """CREATE TABLE LIGHTRAG_CONFIG (
	                workspace varchar(255) NOT NULL,
	                id TEXT NOT NULL,
                    value JSONB NOT NULL,
                    create_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
	                CONSTRAINT LIGHTRAG_CONFIG_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_DOC_STATUS": {
        "ddl": """CREATE TABLE LIGHTRAG_DOC_STATUS (
	               workspace varchar(255) NOT NULL,
	               id varchar(255) NOT NULL,
	               content_summary varchar(255) NULL,
	               content_length int4 NULL,
	               chunks_count int4 NULL,
	               status varchar(64) NULL,
	               file_path TEXT NULL,
	               chunks_list JSONB NULL DEFAULT '[]'::jsonb,
	               track_id varchar(255) NULL,
	               metadata JSONB NULL DEFAULT '{}'::jsonb,
	               error_msg TEXT NULL,
	               -- content_hash is TEXT (not VARCHAR(N)) so the column is
	               -- agnostic to the hash algorithm. Today's pipeline writes
	               -- 64-char SHA-256 hex; future algos (SHA-512, base64) do
	               -- not require a schema change.
	               content_hash TEXT NULL,
	               created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
	               updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
	               CONSTRAINT LIGHTRAG_DOC_STATUS_PK PRIMARY KEY (workspace, id)
	              )"""
    },
    "LIGHTRAG_FULL_ENTITIES": {
        "ddl": """CREATE TABLE LIGHTRAG_FULL_ENTITIES (
                    id VARCHAR(255),
                    workspace VARCHAR(255),
                    entity_names JSONB,
                    count INTEGER,
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT LIGHTRAG_FULL_ENTITIES_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_FULL_RELATIONS": {
        "ddl": """CREATE TABLE LIGHTRAG_FULL_RELATIONS (
                    id VARCHAR(255),
                    workspace VARCHAR(255),
                    relation_pairs JSONB,
                    count INTEGER,
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT LIGHTRAG_FULL_RELATIONS_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_ENTITY_CHUNKS": {
        "ddl": """CREATE TABLE LIGHTRAG_ENTITY_CHUNKS (
                    id VARCHAR(512),
                    workspace VARCHAR(255),
                    chunk_ids JSONB,
                    count INTEGER,
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT LIGHTRAG_ENTITY_CHUNKS_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_RELATION_CHUNKS": {
        "ddl": """CREATE TABLE LIGHTRAG_RELATION_CHUNKS (
                    id VARCHAR(1024),
                    workspace VARCHAR(255),
                    chunk_ids JSONB,
                    count INTEGER,
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT LIGHTRAG_RELATION_CHUNKS_PK PRIMARY KEY (workspace, id)
                    )"""
    },
    "LIGHTRAG_CHUNK_KG_REFS": {
        "ddl": """CREATE TABLE LIGHTRAG_CHUNK_KG_REFS (
                    id VARCHAR(255),
                    workspace VARCHAR(255),
                    entity_names JSONB,
                    relation_pairs JSONB,
                    create_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    update_time TIMESTAMP(0) DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT LIGHTRAG_CHUNK_KG_REFS_PK PRIMARY KEY (workspace, id)
                    )"""
    },
}


SQL_TEMPLATES = {
    # SQL for KVStorage
    "get_by_id_full_docs": """SELECT id, COALESCE(content, '') as content,
                                COALESCE(doc_name, '') as file_path,
                                sidecar_location,
                                parse_format,
                                content_hash,
                                process_options,
                                COALESCE(chunk_options, '{}'::jsonb) as chunk_options,
                                parse_engine
                                FROM LIGHTRAG_DOC_FULL WHERE workspace=$1 AND id=$2
                            """,
    "get_by_id_text_chunks": """SELECT id, tokens, COALESCE(content, '') as content,
                                chunk_order_index, full_doc_id, file_path,
                                COALESCE(llm_cache_list, '[]'::jsonb) as llm_cache_list,
                                COALESCE(heading, '{}'::jsonb) as heading,
                                COALESCE(sidecar, '{}'::jsonb) as sidecar,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_DOC_CHUNKS WHERE workspace=$1 AND id=$2
                            """,
    "get_by_id_llm_response_cache": """SELECT id, original_prompt, return_value, chunk_id, cache_type, queryparam,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_LLM_CACHE WHERE workspace=$1 AND id=$2
                               """,
    "get_by_ids_full_docs": """SELECT id, COALESCE(content, '') as content,
                                 COALESCE(doc_name, '') as file_path,
                                 sidecar_location,
                                 parse_format,
                                 content_hash,
                                 process_options,
                                 COALESCE(chunk_options, '{}'::jsonb) as chunk_options,
                                 parse_engine
                                 FROM LIGHTRAG_DOC_FULL WHERE workspace=$1 AND id = ANY($2)
                            """,
    "get_by_ids_text_chunks": """SELECT id, tokens, COALESCE(content, '') as content,
                                  chunk_order_index, full_doc_id, file_path,
                                  COALESCE(llm_cache_list, '[]'::jsonb) as llm_cache_list,
                                  COALESCE(heading, '{}'::jsonb) as heading,
                                  COALESCE(sidecar, '{}'::jsonb) as sidecar,
                                  EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                  EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                   FROM LIGHTRAG_DOC_CHUNKS WHERE workspace=$1 AND id = ANY($2)
                                """,
    "get_by_ids_llm_response_cache": """SELECT id, original_prompt, return_value, chunk_id, cache_type, queryparam,
                                 EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                 EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                 FROM LIGHTRAG_LLM_CACHE WHERE workspace=$1 AND id = ANY($2)
                                """,
    "get_by_id_full_entities": """SELECT id, entity_names, count,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_FULL_ENTITIES WHERE workspace=$1 AND id=$2
                               """,
    "get_by_id_full_relations": """SELECT id, relation_pairs, count,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_FULL_RELATIONS WHERE workspace=$1 AND id=$2
                               """,
    "get_by_ids_full_entities": """SELECT id, entity_names, count,
                                 EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                 EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                 FROM LIGHTRAG_FULL_ENTITIES WHERE workspace=$1 AND id = ANY($2)
                                """,
    "get_by_ids_full_relations": """SELECT id, relation_pairs, count,
                                 EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                 EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                 FROM LIGHTRAG_FULL_RELATIONS WHERE workspace=$1 AND id = ANY($2)
                                """,
    "get_by_id_entity_chunks": """SELECT id, chunk_ids, count,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_ENTITY_CHUNKS WHERE workspace=$1 AND id=$2
                               """,
    "get_by_id_relation_chunks": """SELECT id, chunk_ids, count,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_RELATION_CHUNKS WHERE workspace=$1 AND id=$2
                               """,
    "get_by_ids_entity_chunks": """SELECT id, chunk_ids, count,
                                 EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                 EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                 FROM LIGHTRAG_ENTITY_CHUNKS WHERE workspace=$1 AND id = ANY($2)
                                """,
    "get_by_ids_relation_chunks": """SELECT id, chunk_ids, count,
                                 EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                 EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                 FROM LIGHTRAG_RELATION_CHUNKS WHERE workspace=$1 AND id = ANY($2)
                                """,
    "get_by_id_chunk_kg_refs": """SELECT id, entity_names, relation_pairs,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_CHUNK_KG_REFS WHERE workspace=$1 AND id=$2
                               """,
    "get_by_ids_chunk_kg_refs": """SELECT id, entity_names, relation_pairs,
                                 EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                 EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                 FROM LIGHTRAG_CHUNK_KG_REFS WHERE workspace=$1 AND id = ANY($2)
                                """,
    "get_by_id_config": """SELECT id, value,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_CONFIG WHERE workspace=$1 AND id=$2
                            """,
    "get_by_ids_config": """SELECT id, value,
                                EXTRACT(EPOCH FROM create_time)::BIGINT as create_time,
                                EXTRACT(EPOCH FROM update_time)::BIGINT as update_time
                                FROM LIGHTRAG_CONFIG WHERE workspace=$1 AND id = ANY($2)
                            """,
    "filter_keys": "SELECT id FROM {table_name} WHERE workspace=$1 AND id IN ({ids})",
    # Pipeline-derived columns (sidecar_location / parse_format / content_hash /
    # process_options / chunk_options / parse_engine) are guarded with COALESCE
    # so a partial upsert (e.g. a caller writing only ``content`` + ``doc_name``)
    # does not silently overwrite metadata recorded by _persist_parsed_full_docs.
    # ``content`` and ``doc_name`` themselves are always overwritten — they are
    # the primary payload, never a candidate for preservation.
    # For the string columns we use NULLIF('', ...) so that an empty string from
    # a default-bearing caller is treated as "no value, preserve existing".
    # For chunk_options (JSONB) we treat NULL or the empty-object literal as
    # "no value, preserve existing".
    "upsert_doc_full": """INSERT INTO LIGHTRAG_DOC_FULL (id, content, doc_name, workspace,
                            sidecar_location, parse_format, content_hash,
                            process_options, chunk_options, parse_engine)
                        VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                        ON CONFLICT (workspace,id) DO UPDATE
                           SET content = EXCLUDED.content,
                               doc_name = EXCLUDED.doc_name,
                               sidecar_location = COALESCE(
                                   NULLIF(EXCLUDED.sidecar_location, ''),
                                   LIGHTRAG_DOC_FULL.sidecar_location
                               ),
                               parse_format = COALESCE(
                                   NULLIF(EXCLUDED.parse_format, ''),
                                   LIGHTRAG_DOC_FULL.parse_format
                               ),
                               content_hash = COALESCE(
                                   NULLIF(EXCLUDED.content_hash, ''),
                                   LIGHTRAG_DOC_FULL.content_hash
                               ),
                               process_options = COALESCE(
                                   NULLIF(EXCLUDED.process_options, ''),
                                   LIGHTRAG_DOC_FULL.process_options
                               ),
                               chunk_options = CASE
                                   WHEN EXCLUDED.chunk_options IS NULL
                                     OR EXCLUDED.chunk_options = '{}'::jsonb
                                   THEN LIGHTRAG_DOC_FULL.chunk_options
                                   ELSE EXCLUDED.chunk_options
                               END,
                               parse_engine = COALESCE(
                                   NULLIF(EXCLUDED.parse_engine, ''),
                                   LIGHTRAG_DOC_FULL.parse_engine
                               ),
                               update_time = CURRENT_TIMESTAMP
                       """,
    "upsert_llm_response_cache": """INSERT INTO LIGHTRAG_LLM_CACHE(workspace,id,original_prompt,return_value,chunk_id,cache_type,queryparam)
                                      VALUES ($1, $2, $3, $4, $5, $6, $7)
                                      ON CONFLICT (workspace,id) DO UPDATE
                                      SET original_prompt = EXCLUDED.original_prompt,
                                      return_value=EXCLUDED.return_value,
                                      chunk_id=EXCLUDED.chunk_id,
                                      cache_type=EXCLUDED.cache_type,
                                      queryparam=EXCLUDED.queryparam,
                                      update_time = CURRENT_TIMESTAMP
                                     """,
    "upsert_text_chunk": """INSERT INTO LIGHTRAG_DOC_CHUNKS (workspace, id, tokens,
                      chunk_order_index, full_doc_id, content, file_path, llm_cache_list,
                      heading, sidecar, create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET tokens=EXCLUDED.tokens,
                      chunk_order_index=EXCLUDED.chunk_order_index,
                      full_doc_id=EXCLUDED.full_doc_id,
                      content = EXCLUDED.content,
                      file_path=EXCLUDED.file_path,
                      llm_cache_list=EXCLUDED.llm_cache_list,
                      heading=EXCLUDED.heading,
                      sidecar=EXCLUDED.sidecar,
                      update_time = EXCLUDED.update_time
                     """,
    "upsert_config": """INSERT INTO LIGHTRAG_CONFIG (workspace, id, value)
                      VALUES ($1, $2, $3)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET value=EXCLUDED.value,
                      update_time = CURRENT_TIMESTAMP
                     """,
    "upsert_full_entities": """INSERT INTO LIGHTRAG_FULL_ENTITIES (workspace, id, entity_names, count,
                      create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET entity_names=EXCLUDED.entity_names,
                      count=EXCLUDED.count,
                      update_time = EXCLUDED.update_time
                     """,
    "upsert_full_relations": """INSERT INTO LIGHTRAG_FULL_RELATIONS (workspace, id, relation_pairs, count,
                      create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET relation_pairs=EXCLUDED.relation_pairs,
                      count=EXCLUDED.count,
                      update_time = EXCLUDED.update_time
                     """,
    "upsert_entity_chunks": """INSERT INTO LIGHTRAG_ENTITY_CHUNKS (workspace, id, chunk_ids, count,
                      create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET chunk_ids=EXCLUDED.chunk_ids,
                      count=EXCLUDED.count,
                      update_time = EXCLUDED.update_time
                     """,
    "upsert_relation_chunks": """INSERT INTO LIGHTRAG_RELATION_CHUNKS (workspace, id, chunk_ids, count,
                      create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET chunk_ids=EXCLUDED.chunk_ids,
                      count=EXCLUDED.count,
                      update_time = EXCLUDED.update_time
                     """,
    "upsert_chunk_kg_refs": """INSERT INTO LIGHTRAG_CHUNK_KG_REFS (workspace, id, entity_names,
                      relation_pairs, create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET entity_names=EXCLUDED.entity_names,
                      relation_pairs=EXCLUDED.relation_pairs,
                      update_time = EXCLUDED.update_time
                     """,
    # SQL for VectorStorage
    "upsert_chunk": """INSERT INTO {table_name} (workspace, id, tokens,
                      chunk_order_index, full_doc_id, content, content_vector, file_path,
                      create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET tokens=EXCLUDED.tokens,
                      chunk_order_index=EXCLUDED.chunk_order_index,
                      full_doc_id=EXCLUDED.full_doc_id,
                      content = EXCLUDED.content,
                      content_vector=EXCLUDED.content_vector,
                      file_path=EXCLUDED.file_path,
                      update_time = EXCLUDED.update_time
                     """,
    "upsert_entity": """INSERT INTO {table_name} (workspace, id, entity_name, content,
                      content_vector, chunk_ids, file_path, create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6::varchar[], $7, $8, $9)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET entity_name=EXCLUDED.entity_name,
                      content=EXCLUDED.content,
                      content_vector=EXCLUDED.content_vector,
                      chunk_ids=EXCLUDED.chunk_ids,
                      file_path=EXCLUDED.file_path,
                      update_time=EXCLUDED.update_time
                     """,
    "upsert_relationship": """INSERT INTO {table_name} (workspace, id, source_id,
                      target_id, content, content_vector, chunk_ids, file_path, create_time, update_time)
                      VALUES ($1, $2, $3, $4, $5, $6, $7::varchar[], $8, $9, $10)
                      ON CONFLICT (workspace,id) DO UPDATE
                      SET source_id=EXCLUDED.source_id,
                      target_id=EXCLUDED.target_id,
                      content=EXCLUDED.content,
                      content_vector=EXCLUDED.content_vector,
                      chunk_ids=EXCLUDED.chunk_ids,
                      file_path=EXCLUDED.file_path,
                      update_time = EXCLUDED.update_time
                     """,
    "relationships": """
                     SELECT source_id AS src_id,
                            target_id AS tgt_id,
                            EXTRACT(EPOCH FROM create_time)::BIGINT AS created_at
                     FROM {table_name}
                     WHERE workspace = $1
                       AND content_vector <=> $4::{vector_cast} < $2
                     ORDER BY content_vector <=> $4::{vector_cast}
                     LIMIT $3;
                     """,
    "entities": """
                SELECT entity_name,
                       EXTRACT(EPOCH FROM create_time)::BIGINT AS created_at
                FROM {table_name}
                WHERE workspace = $1
                  AND content_vector <=> $4::{vector_cast} < $2
                ORDER BY content_vector <=> $4::{vector_cast}
                LIMIT $3;
                """,
    "chunks": """
              SELECT id,
                     content,
                     file_path,
                     full_doc_id,
                     EXTRACT(EPOCH FROM create_time)::BIGINT AS created_at
              FROM {table_name}
              WHERE workspace = $1{doc_filter}
                AND content_vector <=> $4::{vector_cast} < $2
              ORDER BY content_vector <=> $4::{vector_cast}
              LIMIT $3;
              """,
    # DROP tables
    "drop_specifiy_table_workspace": """
        DELETE FROM {table_name} WHERE workspace=$1
       """,
}
