from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import Enum
import os
from dotenv import load_dotenv
from dataclasses import dataclass, field, fields
from typing import (
    Any,
    ClassVar,
    Collection,
    Literal,
    Sequence,
    TypedDict,
    TypeVar,
    Optional,
    Dict,
    List,
    AsyncIterator,
)
from .utils import EmbeddingFunc, get_env_value, logger
from .types import KnowledgeGraph
from .exceptions import (
    PendingEmbeddingError,
    QueryDocFilterError,
    StorageCapabilityError,
    StorageRecordNotFoundError,
)
from .constants import (
    DEFAULT_HEALTH_READY_TIMEOUT,
    CUSTOM_CHUNK_PATCH_METADATA_KEY,
    DEFAULT_TOP_K,
    DEFAULT_CHUNK_TOP_K,
    DEFAULT_MAX_ENTITY_TOKENS,
    DEFAULT_MAX_RELATION_TOKENS,
    DEFAULT_MAX_TOTAL_TOKENS,
    DEFAULT_OLLAMA_MODEL_NAME,
    DEFAULT_OLLAMA_MODEL_TAG,
    DEFAULT_OLLAMA_MODEL_SIZE,
    DEFAULT_OLLAMA_CREATED_AT,
    DEFAULT_OLLAMA_DIGEST,
)

# use the .env that is inside the current folder
# allows to use different .env file for each lightrag instance
# the OS environment variables take precedence over the .env file
load_dotenv(dotenv_path=".env", override=False)


class OllamaServerInfos:
    def __init__(self, name=None, tag=None):
        self._lightrag_name = name or os.getenv(
            "OLLAMA_EMULATING_MODEL_NAME", DEFAULT_OLLAMA_MODEL_NAME
        )
        self._lightrag_tag = tag or os.getenv(
            "OLLAMA_EMULATING_MODEL_TAG", DEFAULT_OLLAMA_MODEL_TAG
        )
        self.LIGHTRAG_SIZE = DEFAULT_OLLAMA_MODEL_SIZE
        self.LIGHTRAG_CREATED_AT = DEFAULT_OLLAMA_CREATED_AT
        self.LIGHTRAG_DIGEST = DEFAULT_OLLAMA_DIGEST

    @property
    def LIGHTRAG_NAME(self):
        return self._lightrag_name

    @LIGHTRAG_NAME.setter
    def LIGHTRAG_NAME(self, value):
        self._lightrag_name = value

    @property
    def LIGHTRAG_TAG(self):
        return self._lightrag_tag

    @LIGHTRAG_TAG.setter
    def LIGHTRAG_TAG(self, value):
        self._lightrag_tag = value

    @property
    def LIGHTRAG_MODEL(self):
        return f"{self._lightrag_name}:{self._lightrag_tag}"


class TextChunkSchema(TypedDict):
    tokens: int
    content: str
    full_doc_id: str
    chunk_order_index: int


T = TypeVar("T")
_PendingT = TypeVar("_PendingT")


@dataclass
class QueryParam:
    """Configuration parameters for query execution in LightRAG."""

    mode: Literal["local", "global", "hybrid", "naive", "mix", "bypass"] = "mix"
    """Specifies the retrieval mode:
    - "local": Focuses on context-dependent information.
    - "global": Utilizes global knowledge.
    - "hybrid": Combines local and global retrieval methods.
    - "naive": Performs a basic search without advanced techniques.
    - "mix": Integrates knowledge graph and vector retrieval.
    """

    only_need_context: bool = False
    """If True, only returns the retrieved context without generating a response."""

    only_need_prompt: bool = False
    """If True, only returns the generated prompt without producing a response."""

    response_type: str = "Multiple Paragraphs"
    """Defines the response format. Examples: 'Multiple Paragraphs', 'Single Paragraph', 'Bullet Points'.
    A blank value (None, empty or whitespace-only) falls back to 'Multiple Paragraphs'; the REST API rejects whitespace-only text instead."""

    stream: bool = False
    """If True, enables streaming output for real-time responses."""

    top_k: int = get_env_value("TOP_K", DEFAULT_TOP_K, int)
    """Number of top items to retrieve. Represents entities in 'local' mode and relationships in 'global' mode.
    Must be at least 1; a query with a smaller value raises ``QueryTopKError`` (a ``ValueError``)."""

    chunk_top_k: int = get_env_value("CHUNK_TOP_K", DEFAULT_CHUNK_TOP_K, int)
    """Number of text chunks to retrieve initially from vector search and keep after reranking.
    If None, defaults to top_k value. Otherwise must be at least 1, like ``top_k``.
    """

    max_entity_tokens: int = get_env_value(
        "MAX_ENTITY_TOKENS", DEFAULT_MAX_ENTITY_TOKENS, int
    )
    """Maximum number of tokens allocated for entity context in unified token control system."""

    max_relation_tokens: int = get_env_value(
        "MAX_RELATION_TOKENS", DEFAULT_MAX_RELATION_TOKENS, int
    )
    """Maximum number of tokens allocated for relationship context in unified token control system."""

    max_total_tokens: int = get_env_value(
        "MAX_TOTAL_TOKENS", DEFAULT_MAX_TOTAL_TOKENS, int
    )
    """Maximum total tokens budget for the entire query context (entities + relations + chunks + system prompt)."""

    hl_keywords: list[str] = field(default_factory=list)
    """List of high-level keywords to prioritize in retrieval.

    Each keyword is trimmed and blank ones are ignored; when neither list
    holds a usable keyword, both are extracted from the query by the LLM.
    """

    ll_keywords: list[str] = field(default_factory=list)
    """List of low-level keywords to refine retrieval focus.

    Trimmed and filtered like ``hl_keywords``.
    """

    # History messages are only sent to LLM for context, not used for retrieval
    conversation_history: list[dict[str, str]] = field(default_factory=list)
    """Stores past conversation history to maintain context.
    Format: [{"role": "user/assistant", "content": "message"}].
    """

    user_prompt: str | None = None
    """User-provided prompt for the query.
    Additional instructions for LLM. If provided, this will be injected into the prompt template.
    Its purpose is to let the user customize the way LLM generates the response.

    The server may prepend a global prefix (``USER_PROMPT_PREFIX`` /
    ``LightRAG.user_prompt_prefix``) to this value. **If this field is empty,
    the prefix alone becomes the instructions sent to the LLM** -- an empty
    ``user_prompt`` does not disable the prefix. Set
    ``disable_user_prompt_prefix`` (declared at the end of this class) to opt
    out instead.

    Two paths do not receive the prefix: ``bypass`` mode ignores this field
    entirely (empty or not), and a caller-supplied ``system_prompt`` without a
    ``{user_prompt}`` placeholder silently drops it.
    """

    enable_rerank: bool = get_env_value("RERANK_BY_DEFAULT", True, bool)
    """Enable reranking for retrieved text chunks. If True but no rerank model is configured, a warning will be issued.
    Default is True to enable reranking when rerank model is available.
    """

    include_references: bool = False
    """If True, includes reference list in the response for supported endpoints.
    This parameter controls whether the API response includes a references field
    containing citation information for the retrieved content.
    """

    # Declared last on purpose. QueryParam is a plain dataclass, so SDK callers
    # may construct it positionally; inserting a field beside `user_prompt`
    # would silently rebind every positional argument after it (a positional
    # `False` meant for `enable_rerank` would land here instead). New fields
    # belong at the end.
    disable_user_prompt_prefix: bool = False
    """Do not prepend the server-side global prompt prefix to ``user_prompt``.

    The prefix is operator configuration: a request can only opt out of it, it
    can never read or replace it. Default ``False``, i.e. the prefix applies --
    including when ``user_prompt`` is empty, where the prefix alone becomes the
    instructions. Set this to True to take full control of the final text.
    """

    include_retrieval_diagnostics: bool = False
    """Record the chunk IDs that survive each retrieval stage of this query.

    When True, ``raw_data["metadata"]["retrieval_diagnostics"]`` lists chunk IDs
    after retrieval, merge, rerank, ``chunk_top_k`` and token truncation, and in
    the final context. The IDs come from the query being answered, with no extra
    retrieval or LLM call. Of the HTTP endpoints, only ``/query/data`` returns
    them. If retrieval runs but leaves no evidence, ``aquery_data`` includes
    the stages reached in the failure metadata. Default False.
    """

    # Declared last for the same reason as ``disable_user_prompt_prefix``.
    doc_ids: list[str] | None = None
    """Answer from these documents only. ``None`` (default) searches all.

    Supported in every retrieval mode; ``bypass`` refuses it. Every chunk
    sent to the LLM, and every reference, comes from the listed documents. In
    ``naive`` mode the chunk vector storage filters its own search. The graph
    modes start from the selected documents' chunks and show only the
    entities and relations those chunks name, each with only their chunks
    and file paths; entity and relation descriptions are not filtered, since
    each summarizes every document that mentions the object. Data indexed
    before the ``chunk_kg_refs`` forward index existed adds no entities or
    relations until ``lightrag-rebuild-chunk-kg-refs`` has run. See
    docs/design/DocIdsGraphQueries.md.

    The query fails with ``QueryDocFilterError`` before any retrieval when an
    id does not name a PROCESSED document, or when the chunk vector storage
    cannot filter by document (``BaseVectorStorage.doc_filter_unavailable``).

    A relevance filter, not access control: it limits which chunks are
    retrieved, and workspaces remain the isolation mechanism.
    """


@dataclass
class StorageNameSpace(ABC):
    namespace: str
    workspace: str
    global_config: dict[str, Any]

    async def initialize(self):
        """Initialize the storage"""
        pass

    async def finalize(self):
        """Finalize the storage"""
        pass

    def health_check_key(self) -> tuple[int, str | None] | None:
        """Return (client identity, optional collection) or None for local storage.

        Remote stores must override this and health_check. An unopened client
        needs a distinct key so its initialization error is reported.
        """
        return None

    async def health_check(
        self, *, timeout: float = DEFAULT_HEALTH_READY_TIMEOUT
    ) -> bool:
        """Prove that the storage can serve right now.

        Raise when it cannot: the backend is unreachable, the storage was
        never initialized or was already finalized, or the object it serves
        from (a collection, an index) is gone. Return ``True`` when a remote
        backend answered, ``False`` when the storage is in-process and there
        is nothing to reach.

        Backends with a remote server override this with the cheapest round
        trip that proves it: a ping, ``SELECT 1``, a connectivity check, or
        a lookup of their own collection. The probe must never write and
        must stay cheap, since readiness probes call it every few seconds.
        The caller bounds the await. Blocking SDK calls must also pass
        the timeout in seconds to the driver to release executor workers.
        """
        return False

    @abstractmethod
    async def index_done_callback(self) -> None:
        """Commit the storage operations after indexing.

        **On a raise, say whether a durable reference could be gone.** A
        backend able to prove this failure discarded nothing -- every
        buffered operation still buffered, or the commit itself landed and
        only a step after it failed -- raises
        ``lightrag.exceptions.ReferencesIntactFlushError`` (a subclass is
        fine, so a backend may keep its own hierarchy). Any other exception
        tells the caller to assume an operation was dropped and to quarantine
        whatever named it, which is what a backend that implements nothing
        keeps.

        Prove it for the WHOLE flush: one that dropped a permanently-rejected
        operation while retaining a retryable one has lost a reference, and
        the honest answer for that flush is the default.

        Why a caller needs the answer and what it costs when it cannot have
        it: *LLM extraction cache reachability* in
        ``docs/design/PurgeRecoveryContract.md``.
        """

    async def drop_pending_index_ops(self) -> None:
        """Discard any not-yet-flushed buffered index ops.

        Backends that defer writes to ``index_done_callback`` (via an
        in-memory ``_pending_*`` buffer) override this to clear that buffer.
        The pipeline calls it when a batch is aborting on an internal error:
        every still-buffered record belongs to a document that is being
        marked FAILED and fully reprocessed on the next run, so dropping the
        buffer is safe and prevents the poisoned/stale records from being
        re-flushed by the remaining in-flight documents or carried over to
        the next batch. Immediate-write backends keep the default no-op.
        """
        return None

    async def drop_pending_upserts(
        self, *, cache_types: set[str] | None = None
    ) -> int | None:
        """Discard buffered UPSERTS, keeping buffered deletes.

        The narrow counterpart of ``drop_pending_index_ops``, for a caller
        abandoning writes that must NOT abandon deletions: a buffered delete
        is a tombstone some already-returned operation promised, and dropping
        one is unrecoverable.

        ``cache_types`` restricts the discard to LLM-cache rows of those
        types; a buffer key that does not parse as a cache key is KEPT. Pass
        it whenever the reason to discard is reachability, so the discard
        cannot reach rows no reference can orphan. ``None`` discards every
        buffered upsert, for a caller abandoning the batch outright.

        Returns tri-state, and a caller MUST distinguish all three by
        identity, not truthiness: an ``int`` is the number discarded, ``0``
        means this backend can discard and had nothing buffered, and ``None``
        means it cannot discard at all, so the caller's writes are still
        pending and its fallback is to defer them. Reading ``0`` as ``None``
        reports a loss that did not happen; the reverse reports safety that
        does not hold.

        Backends that cannot separate upserts from deletes keep the default
        ``None``. Only ``OpenSearchKVStorage`` overrides it today.

        Why the tombstones, the cache types and the fallback are what they
        are: *LLM extraction cache reachability* in
        ``docs/design/PurgeRecoveryContract.md``.
        """
        return None

    async def has_pending_index_ops(self, *, include_deletes: bool = False) -> bool:
        """Whether buffered upserts are still waiting for a commit.

        For a caller that is about to DROP this buffer, or to publish another
        namespace that depends on it, and must not read a successful
        ``index_done_callback`` as proof that everything landed: a per-item
        backend can retain retryable failures (408/429/5xx) and return
        normally. Everywhere that residue heals on the next flush it is
        accepted (see *LLM extraction cache reachability* in
        ``docs/design/PurgeRecoveryContract.md``) — ask here only where the
        buffer is about to be discarded or the process is about to exit.

        "About to exit" means every commit from there on, not just the last
        one: a shutdown that publishes a dependent namespace BEFORE a later
        gate can quarantine it has already put the row on disk, where no
        quarantine reaches it.

        UPSERTS only by default. A retained tombstone carries no reference and
        does not make another namespace's rows unreachable, which is all the
        reachability caller asks. ``include_deletes=True`` counts retained
        tombstones too, for a caller that must know whether a DELETE landed:
        the configuration store confirms a drop by strict read-back, and a
        buffered tombstone answers that read as "gone" before the server
        agrees (*Claiming a baseline atomically* in
        ``docs/design/ConfigurationStorageContract.md``).

        The default is ``False``, which is the truth for an immediate-write or
        snapshot backend (no per-operation buffer, nothing to retain) and an
        UNIMPLEMENTED answer for a deferred per-item backend, which does buffer
        and does retain. The two OpenSearch storages that are asked today --
        ``OpenSearchKVStorage`` (the configuration store's flush) and
        ``OpenSearchVectorDBStorage`` (the rebuild tool, before it records a
        baseline) -- override it. Before querying this on any other buffering
        backend, implement it there: a confident ``False`` over a non-empty
        buffer is worse than no method at all.
        """
        return False

    @abstractmethod
    async def drop(self) -> dict[str, str]:
        """Drop all data from storage and clean up resources

        This abstract method defines the contract for dropping all data from a storage implementation.
        Each storage type must implement this method to:
        1. Clear all data from memory and/or external storage
        2. Remove any associated storage files if applicable
        3. Reset the storage to its initial state
        4. Handle cleanup of any resources
        5. Notify other processes if necessary
        6. This action should persistent the data to disk immediately.

        Returns:
            dict[str, str]: Operation status and message with the following format:
                {
                    "status": str,  # "success" or "error"
                    "message": str  # "data dropped" on success, error details on failure
                }

        Implementation specific:
        - On success: return {"status": "success", "message": "data dropped"}
        - On failure: return {"status": "error", "message": "<error details>"}
        - If not supported: return {"status": "error", "message": "unsupported"}
        """


@dataclass
class BaseVectorStorage(StorageNameSpace, ABC):
    requires_embedding_func: ClassVar[bool] = True

    embedding_func: EmbeddingFunc | None
    cosine_better_than_threshold: float = field(default=0.2)
    meta_fields: set[str] = field(default_factory=set)

    def _validate_embedding_func(self):
        """Validate the backend's embedding function requirement.

        This method should be called at the beginning of __post_init__
        in all vector storage implementations. Backends that never materialize
        vectors may set ``requires_embedding_func`` to ``False``.

        Raises:
            ValueError: If the backend requires embedding_func and it is None
        """
        if self.requires_embedding_func and self.embedding_func is None:
            raise ValueError(
                "embedding_func is required for vector storage. "
                "Please provide a valid EmbeddingFunc instance."
            )

    async def _embed_pending_batches(
        self,
        items: Sequence[_PendingT],
        contents: Sequence[str],
        store_batch: Callable[[Sequence[_PendingT], Any], None],
    ) -> None:
        """Embed a flush's pending ``contents`` and hand each batch to ``store_batch``.

        For the deferred-embedding flush of a vector backend. ``contents[i]``
        is ``items[i]``'s text; the batches are ``embedding_batch_num`` long
        (``self._max_batch_size``) and run concurrently. ``store_batch``
        receives a batch's items with their vectors, one row each, and caches
        them on the pending docs.

        Rules for the caller:

        * A batch that succeeds is stored even when another one fails, so the
          next flush of the same buffer embeds only what is still missing.
          Then ``PendingEmbeddingError`` is raised from the first failure (a
          ``BaseException`` such as cancellation is raised as is): the flush
          still fails, nothing is written to the store, and the buffer stays
          intact, so the flush may be re-run. A cached vector is valid for its pending
          doc's content only; ``upsert`` replacing the doc drops it.
        * A batch whose vector count does not match its texts is a failure
          (``RuntimeError``) and is not stored.
        * Store nothing but the vectors: the store write comes after this
          returns, and only if it returns.
        * ``store_batch`` is synchronous: it only converts and caches. This
          helper yields to the event loop after every stored batch, so a
          large flush stays cooperative without a counter in each backend.

        See *Deferred-embedding protocol* in
        ``docs/design/FileBackedSnapshotContract.md``.
        """
        batch_size = self._max_batch_size
        batches = [
            (items[i : i + batch_size], contents[i : i + batch_size])
            for i in range(0, len(contents), batch_size)
        ]
        logger.info(
            f"[{self.workspace}] {self.namespace} flush: embedding "
            f"{len(contents)} vectors in {len(batches)} batch(es) "
            f"(batch_num={batch_size})"
        )
        # return_exceptions: wait for every batch, so a failed one neither
        # discards the vectors the others bought nor leaves them running
        # detached after the flush has failed.
        results = await asyncio.gather(
            *[
                self.embedding_func(batch_contents, context="document")
                for _, batch_contents in batches
            ],
            return_exceptions=True,
        )
        failures: list[BaseException] = []
        stored = 0
        for (batch_items, batch_contents), result in zip(batches, results):
            if isinstance(result, BaseException):
                failures.append(result)
                continue
            if len(result) != len(batch_contents):
                failures.append(
                    RuntimeError(
                        f"[{self.workspace}] Embedding count mismatch: expected "
                        f"{len(batch_contents)}, got {len(result)}"
                    )
                )
                continue
            store_batch(batch_items, result)
            stored += len(batch_items)
            # The only yield of the conversion: one per batch, so a large
            # flush never holds the event loop for more than one batch.
            await asyncio.sleep(0)
        if not failures:
            return
        logger.error(
            f"[{self.workspace}] Error embedding pending vector ops "
            f"(upserts={len(contents)}, {stored} embedded and kept for the "
            f"next flush): {failures[0]}"
        )
        # A cancellation or interpreter exit outranks a provider error.
        for failure in failures:
            if not isinstance(failure, Exception):
                raise failure
        raise PendingEmbeddingError(
            f"[{self.workspace}] {self.namespace}: {len(failures)} of "
            f"{len(batches)} embedding batch(es) failed: {failures[0]}",
            tuple(failures),
        ) from failures[0]

    @staticmethod
    def _collection_suffix_for(model_name: Any, embedding_dim: Any) -> str | None:
        """Fold a model name and dimension into a container-name suffix.

        The single definition of the fold, shared by the container this
        instance is configured for and by ``model_container_name``. Returns
        ``None`` when the name is not a non-blank string.
        """
        import re

        if not isinstance(model_name, str):
            return None
        model_name = model_name.strip()
        if not model_name:
            return None
        safe_model_name = re.sub(r"[^a-zA-Z0-9_]", "_", model_name.lower())
        return f"{safe_model_name}_{embedding_dim}d"

    def _generate_collection_suffix(self) -> str | None:
        """Generates collection/table suffix from embedding_func.

        Return suffix if model_name exists in embedding_func, otherwise return None.
        Note: embedding_func is guaranteed to exist (validated in __post_init__).

        Returns:
            str | None: Suffix string e.g. "text_embedding_3_large_3072d", or None if model_name not available
        """
        # model_name is optional in EmbeddingFunc; embedding_dim is required.
        return self._collection_suffix_for(
            getattr(self.embedding_func, "model_name", None),
            self.embedding_func.embedding_dim,
        )

    def model_container_name(self, model_name: str, embedding_dim: int) -> str | None:
        """Name of this workspace+namespace's container for ANOTHER model.

        ``None`` on a backend whose container name does not encode the model
        (the default), or when the arguments cannot name one. The rebuild tool
        uses it to vouch for the container a recorded baseline names.
        """
        return None

    async def unvouched_sibling_containers(self) -> list[str]:
        """Sibling-shaped containers ``drop_sibling_models`` would refuse to touch.

        Read-only. These match this workspace's naming pattern but carry no
        evidence of who owns them; an operator who confirms them passes the
        names back as ``vouched``. Empty on every backend whose ownership
        evidence is always present (the default). Raises on a backend error.
        """
        return []

    async def drop_sibling_models(
        self, vouched: Collection[str] = ()
    ) -> dict[str, str]:
        """Clear this workspace's data from every OTHER embedding model's container.

        ``drop()`` empties only the container of the model this instance is
        configured for. That is what ``lightrag-rebuild-vdb`` needs: until a
        target's rebuild succeeds its baseline has not moved, and the previous
        model's container is what the operator falls back to by reverting the
        configuration. A workspace clear has no such fallback to keep, and a
        container left behind is adopted by the next start that names its
        model -- see *Workspace clear and sibling model containers* in
        ``docs/design/VectorSpaceProvenance.md``.

        Rules:
          - Call it only under the same precondition as ``drop()``, and only
            once nothing can still fall back to a sibling: after ``drop()`` in
            a clear, after the baseline moved in a rebuild.
          - Containers are selected by evidence of ownership (see each
            override), never by name pattern alone. ``vouched`` names
            containers the CALLER has evidence for (a recorded baseline, an
            operator's confirmation); a backend whose own evidence is always
            present ignores it.
          - A candidate left in place for want of evidence is an ERROR
            result, never a silent success.

        Backends whose containers are named per model override this; the
        default has no siblings.

        Returns:
            dict[str, str]: ``{"status": "success"|"error", "message": str}``
        """
        return {"status": "success", "message": "no sibling model containers"}

    async def drop_all_models(self, vouched: Collection[str] = ()) -> dict[str, str]:
        """``drop()`` plus ``drop_sibling_models()``: the workspace-clear contract.

        Siblings are only touched once the active container is cleared, so a
        failed ``drop()`` is reported as is. Both results are surfaced when the
        sibling step fails, since the active model's data is already gone then.
        Never call it from a rebuild: it removes the containers a failed
        rebuild falls back to.
        """
        result = await self.drop()
        if result.get("status") != "success":
            return result
        sibling_result = await self.drop_sibling_models(vouched=vouched)
        if sibling_result.get("status") != "success":
            return {
                "status": "error",
                "message": f"active model cleared; {sibling_result.get('message')}",
            }
        return result

    @abstractmethod
    async def query(
        self,
        query: str,
        top_k: int,
        query_embedding: list[float] = None,
        *,
        doc_ids: Collection[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Query the vector storage and retrieve top_k results.

        Args:
            query: The query string to search for
            top_k: Number of top results to return
            query_embedding: Optional pre-computed embedding for the query.
                           If provided, skips embedding computation for better performance.
            doc_ids: Return only rows whose ``full_doc_id`` is one of these
                (the top ``top_k`` among them, not a filtered global top
                ``top_k``), each row carrying its ``full_doc_id``. ``None``
                searches every row; an empty collection returns ``[]``.

        Rules for ``doc_ids``:

        * Pass it only when :meth:`doc_filter_unavailable` returns ``None``.
          An implementation that cannot honour it must raise
          ``QueryDocFilterError`` (see :meth:`_doc_filter_ids`), never answer
          unfiltered: callers rely on the filter for which documents an
          answer may draw from.
        * Callers still check each row's ``full_doc_id`` (a guard against a
          backend that ignores the filter).
        """

    def doc_filter_unavailable(self) -> str | None:
        """Why ``query(doc_ids=...)`` cannot run now, or ``None`` when it can.

        The default refuses: a storage opts in by overriding this and
        honouring ``doc_ids`` in :meth:`query`. Built-in storages that support
        it do so on the chunk namespace only (the one whose rows carry
        ``full_doc_id``); callers must not assume the answer never changes.
        """
        return f"{type(self).__name__} cannot filter a vector search by document"

    def _doc_filter_ids(self, doc_ids: Collection[str] | None) -> list[str] | None:
        """``doc_ids`` as a sorted list, or ``None`` when unset.

        Raises ``QueryDocFilterError`` with :meth:`doc_filter_unavailable`'s
        reason when this storage cannot filter now. Implementations call it
        first in :meth:`query`.
        """
        if doc_ids is None:
            return None
        if isinstance(doc_ids, str):
            raise TypeError("doc_ids must be a collection of document ids")
        reason = self.doc_filter_unavailable()
        if reason is not None:
            raise QueryDocFilterError(reason)
        return sorted(set(doc_ids))

    def _chunk_doc_filter_unavailable(self) -> str | None:
        """The built-in storages' namespace rule: only rows that carry
        ``full_doc_id`` (the chunk namespace) can be filtered by document."""
        if "full_doc_id" in self.meta_fields:
            return None
        return (
            f"{type(self).__name__} ({self.namespace}) stores no full_doc_id; "
            f"only the chunk vector storage can filter by document"
        )

    @abstractmethod
    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Insert or update vectors in the storage.

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Multi-worker note:
            Backends that buffer writes in process memory (e.g.
            OpenSearchVectorDBStorage) keep the buffer
            process-local. In a multi-worker deployment (e.g.
            lightrag-gunicorn) other workers will not observe these writes
            until the writing worker has called index_done_callback().
            Callers that depend on cross-worker read-after-write visibility
            must explicitly await index_done_callback() before relying on
            reads from another worker.
        """

    @abstractmethod
    async def delete_entity(self, entity_name: str) -> None:
        """Delete a single entity by its name.

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Multi-worker note: see ``upsert`` -- buffered tombstones are
        process-local until index_done_callback() runs.
        """

    @abstractmethod
    async def delete_entity_relation(self, entity_name: str) -> None:
        """Delete relations for a given entity.

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Multi-worker note: see ``upsert`` -- backends may prune their
        in-process buffer in addition to issuing a server-side delete,
        so cross-worker visibility still follows the index_done_callback
        contract.
        """

    @abstractmethod
    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get vector data by its ID

        Args:
            id: The unique identifier of the vector

        Returns:
            The vector data if found, or None if not found
        """
        pass

    @abstractmethod
    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get multiple vector data by their IDs

        Args:
            ids: List of unique identifiers

        Returns:
            List of vector data objects that were found
        """
        pass

    async def get_by_ids_strict(self, ids: list[str]) -> list[dict[str, Any] | None]:
        """Point read with complete-or-raise semantics, one entry per id.

        Returns a list aligned with ``ids``: the record, in the shape
        ``get_by_ids`` returns (``id`` included), or ``None`` only when the
        backend positively determined that the id is absent. A transport or
        server error, a response that failed for some items, or a container
        that cannot be read MUST raise -- never a ``None`` slot and never a
        short list. Writes this instance still buffers are served the way
        ``get_by_ids`` serves them.

        It exists because ``get_by_ids`` may answer a failed read with a miss
        (logged, then ``[]`` or ``None`` slots), which is harmless where a miss
        only defers or displays something. Use this one wherever a miss drives
        a decision, as the offline ``lightrag-rebuild-vdb`` check does.

        The default raises :class:`~lightrag.exceptions.StorageCapabilityError`:
        a backend without it cannot prove a miss, and callers must treat that
        as "unknown", never as "absent".
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not support strict point reads"
        )

    async def get_exact_count(self) -> int:
        """Return the exact number of persisted records ``get_by_ids`` can address.

        An optional maintenance capability, consumed by the offline
        consistency check in ``lightrag/tools/rebuild_vdb.py``. Rules for
        implementers:

        * count this namespace and workspace only, in the id space
          ``get_by_ids`` answers;
        * exact or raise: a transport error, an unreadable container, writes
          still buffered in this process, or an index whose parts disagree
          raise ``StorageCapabilityError`` -- never return an estimate, and
          never return zero for "could not tell";
        * read-only: never repair what the count finds.

        The default raises ``StorageCapabilityError``, so the check reports
        the target ``inconclusive`` rather than guessing.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not support exact persisted counts"
        )

    @abstractmethod
    async def delete(self, ids: list[str]):
        """Delete vectors with specified IDs

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Multi-worker note: see ``upsert`` -- buffered tombstones are
        process-local until index_done_callback() runs.

        Args:
            ids: List of vector IDs to be deleted
        """

    @abstractmethod
    async def get_vectors_by_ids(self, ids: list[str]) -> dict[str, list[float]]:
        """Get vectors by their IDs, returning only ID and vector data for efficiency

        Args:
            ids: List of unique identifiers

        Returns:
            Dictionary mapping IDs to their vector embeddings
            Format: {id: [vector_values], ...}. Each list belongs to the
            caller: editing it must not change what the storage holds or
            will write, so an implementation returning a buffered vector
            returns a copy.
        """
        pass

    async def is_empty(self) -> bool:
        """Whether this container holds no vectors at all.

        **This is the opposite contract from** ``BaseKVStorage.is_empty`` and
        the difference is not cosmetic. That one catches its errors and answers
        ``True``; this one MUST answer ``True`` only when it positively read
        the container and found nothing, and MUST raise otherwise. The reason
        is the direction each answer is used in: the startup gate refuses a
        deployment on ``True`` here, so an error reported as "empty" is a
        false outage, while the same error on the source side merely skips a
        check. Never borrow a KV implementation for this.

        The same rule rules out ``get_by_ids`` as a substitute: every
        server-backed implementation catches its transport errors, logs, and
        returns an empty list, so a miss and an outage arrive as one value.

        The default raises :class:`~lightrag.exceptions.StorageCapabilityError`
        -- the fail-closed compatibility rule used by ``iter_labels`` and
        ``iter_edges``. A backend that has not implemented this is one the gate
        cannot question, which is where every backend stood before the gate
        existed; it must never be read as an answer.

        Returns:
            ``True`` if the container holds no vectors, ``False`` if it holds
            at least one.

        Raises:
            StorageCapabilityError: this backend cannot answer the question.
            Exception: the container could not be read. The caller treats any
                raise as "no evidence" and does not refuse on it.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not support emptiness checks"
        )

    async def vector_space_adoption_pending(self) -> bool:
        """Whether this container holds vectors whose embedding model is unrecorded.

        Answered from state ``initialize()`` already computed, so asking is
        cheap enough for every startup. ``True`` means two things at once: the
        container records no model, AND this process can name one -- a process
        with no ``model_name`` has nothing to record and must answer ``False``,
        or it would invite a caller to pay for evidence no one can act on.

        The default is ``False``, which is the right answer for every backend
        whose container NAME carries the model (Milvus, Qdrant, PostgreSQL):
        there is no marker to adopt, and a second copy of a fact the name
        already carries would only drift.

        Read ``docs/design/VectorSpaceProvenance.md`` before changing what
        counts as pending. In particular this must NOT report a container that
        is merely empty: an empty container is adopted by the backend itself,
        without evidence, because there are no vectors to misdescribe.
        """
        return False

    async def adopt_vector_space(self) -> bool:
        """Record this process's embedding model over a container recording none.

        Called by ``LightRAG.initialize_storages()`` only after a round-trip
        probe has confirmed the stored vectors really came from this model.
        Never call it on unexamined evidence: the recorded name is believed by
        every later start, so a false one disables the gate permanently.

        MUST NOT raise. A marker this process cannot write (a read-only
        account, a denied ``collMod``, a full disk) leaves the container
        exactly where it was -- unmarked, which is where every container was
        before this feature existed. Returning ``False`` costs one more probe
        at the next start; raising would turn a safety feature into an outage.

        Returns:
            Whether the container now records this process's embedding model.
        """
        return False


def normalize_kv_create_time(value: Any) -> int:
    """Coerce a stored ``create_time`` into the int the KV contract promises.

    Stored rows are not always written by the current release: an older
    LightRAG could store ``time.time()`` unrounded (a float), a hand-edited
    ``JsonKVStorage`` file can carry ``null``, and external tooling can leave
    the field a string. Every backend that preserves ``create_time`` across a
    replacement upsert funnels the stored value through here, so the backends
    agree on malformed input instead of each writing its own shape back.

    ``None`` -- the documented "unknown" marker -- maps to ``0`` silently.
    Anything that will not coerce is data corruption rather than a legacy
    shape, so it is logged before falling back to ``0``.
    """
    if value is None:
        return 0
    if isinstance(value, bool):
        # bool is an int subclass, so int(True) would record 1. A boolean
        # timestamp is corruption, not a legacy shape -- and OpenSearch's
        # server-side equivalent cannot coerce it either, so both answer 0.
        logger.warning(f"KV create_time is a boolean ({value!r}); recording 0")
        return 0
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        # OverflowError is not a ValueError: JSON ``1e309`` decodes to float
        # infinity, and ``int(inf)`` raises it. Without it here a single
        # hand-edited row would abort the whole upsert instead of taking this
        # documented fallback.
        logger.warning(
            f"KV create_time is not a number ({value!r}); recording 0 (unknown)"
        )
        return 0


@dataclass
class BaseKVStorage(StorageNameSpace, ABC):
    embedding_func: EmbeddingFunc

    supports_strict_point_reads: ClassVar[bool] = False
    """Class-level capability flag: the backend implements
    :meth:`get_by_id_strict` with complete-or-raise semantics.

    Unlike the doc_status scheduling API (mandatory ``@abstractmethod`` — see
    :class:`DocStatusStorage`), strict point reads are an OPTIONAL KV
    capability: ``BaseKVStorage`` serves many namespaces (``full_docs``,
    ``text_chunks``, ``llm_response_cache``, ...) and only the ``full_docs``
    stale-stub decision needs it. A backend that does not provide it degrades
    to the conservative path (keep the FAILED stub, never delete on an
    unconfirmed miss). Callers MUST gate on this flag before calling
    :meth:`get_by_id_strict`.
    """

    buffers_writes_per_process: ClassVar[bool] = False
    """Class-level declaration: ``upsert`` stays in a buffer only THIS process
    can read until ``index_done_callback`` flushes it.

    ``LightRAG._admin_write_gate`` keys off this for the chunk-tracking
    namespaces. The document pipeline updates a tracking row under a keyed
    lock but flushes only at the end of the document, so on such a backend an
    admin graph write on another worker would read the row without that
    addition and overwrite it. Where this is ``True`` the admin writers
    therefore take the pipeline ``busy`` reservation, so the two never
    overlap. An immediate-write backend, and one whose buffer every worker
    shares (``JsonKVStorage``), leave it ``False``. See *Admin graph writes*
    in ``docs/design/PipelineConcurrencyContract.md``.
    """

    def discard_buffered_writes(self) -> int:
        """Drop every buffered, uncommitted operation; return how many.

        The synchronous counterpart of ``drop_pending_index_ops``, for
        ``LightRAG._admin_write_gate``: it runs while a cancellation is
        propagating, where an ``await`` could be interrupted by a second one
        and leave the buffer in place. A backend that declares
        ``buffers_writes_per_process`` MUST override it; the default has
        nothing buffered and returns ``0``.
        """
        return 0

    async def has_retained_writes(self) -> bool:
        """Whether a commit returned normally but kept operations it could not write.

        A per-item backend keeps a retryable bulk failure (408/429/5xx) in its
        buffer and returns from ``index_done_callback`` without raising. This
        answers "did the latest commit leave something behind", and must NOT
        count operations buffered after that commit, which no commit has tried
        yet: ``has_pending_index_ops`` does count them, so a caller running
        beside concurrent writers cannot use it for this question.

        A backend that declares ``buffers_writes_per_process`` MUST override
        it; the default has nothing buffered and returns ``False``. See
        ``LightRAG._require_tracking_commit_landed`` for the caller.
        """
        return False

    @abstractmethod
    async def get_by_id(self, id: str) -> dict[str, Any] | None:
        """Get value by id"""

    async def get_by_id_strict(self, id: str) -> dict[str, Any] | None:
        """Point read with complete-or-raise semantics.

        Contract (implemented by backends that declare
        ``supports_strict_point_reads = True``):

        * ``None`` means **confirmed absent** — the backend positively
          determined that no record with this id exists.
        * Any transport/server error, an index/collection that is not ready,
          or a state where absence cannot be positively confirmed (e.g. an
          OpenSearch index that is unexpectedly missing after a restore)
          MUST raise instead of returning ``None``.

        This differs from :meth:`get_by_id`, whose implementations may treat
        failures as a best-effort miss. The base default raises
        :class:`~lightrag.exceptions.StorageCapabilityError`; callers must gate
        on :attr:`supports_strict_point_reads` before calling.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not support strict point reads "
            "(supports_strict_point_reads=False); the caller must fall back "
            "to a non-destructive path instead of trusting a miss."
        )

    @abstractmethod
    async def get_by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        """Get values by ids"""

    @abstractmethod
    async def filter_keys(self, keys: set[str]) -> set[str]:
        """Return keys that do not exist in storage."""

    @abstractmethod
    async def upsert(self, data: dict[str, dict[str, Any]]) -> None:
        """Upsert data

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. update flags to notify other processes that data persistence is needed

        Storage-managed timestamps (binding on every backend):
            1. A key that does not exist yet is stamped with both
               ``create_time`` and ``update_time``. Under concurrency the
               FIRST creation defines ``create_time``: a backend whose insert
               is not naturally atomic must make it so (Mongo's
               ``$setOnInsert``, PG's ``ON CONFLICT``, Redis's ``SET ... NX``)
               instead of letting the last writer's clock win.
            2. A key that already exists keeps its stored ``create_time`` and
               only advances ``update_time`` -- including when ``data``
               replaces the whole value with business fields only, which is
               what the chunk-tracking writers send.
            3. A stored row carrying no ``create_time`` (written before the
               field existed) records ``0`` = unknown. Never invent an
               original timestamp for it: ``0`` is what every read path
               already substitutes, so the row keeps the meaning it had.
            4. A caller-supplied ``create_time`` is ignored on the update
               path. The timestamp is storage-managed, so preserving it must
               not depend on callers round-tripping metadata fields.
            5. Stored values reach ``int`` through
               :func:`normalize_kv_create_time` so the backends agree on
               legacy and malformed shapes.

            ``MongoKVStorage`` (``$setOnInsert``) and ``PGKVStorage``
            (``ON CONFLICT ... DO UPDATE`` that never assigns
            ``create_time``) are the reference implementations: the
            conditional write belongs on the server, not in a client-side
            read-modify-write: a client-side read-then-write cannot keep a
            concurrent first insert or a concurrent delete from moving the
            timestamp, and no later write repairs it, because every update
            preserves what it finds. A backend without such a primitive
            reconstructs one -- ``OpenSearchKVStorage`` with a
            ``scripted_upsert`` bulk action, ``RedisKVStorage`` with a Lua
            script that reads a bounded prefix and writes in the same step --
            rather than reading whole values back.

        Multi-worker note:
            Backends that buffer writes in process memory (e.g.
            OpenSearchKVStorage, since its KV writes were batched) keep the
            buffer process-local. In a multi-worker
            deployment (e.g. lightrag-gunicorn) other workers will not
            observe these writes until the writing worker has called
            index_done_callback(). Callers that depend on cross-worker
            read-after-write visibility must explicitly await
            index_done_callback() before relying on reads from another
            worker.
        """

    @abstractmethod
    async def delete(self, ids: list[str]) -> None:
        """Delete specific records from storage by their IDs

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. update flags to notify other processes that data persistence is needed

        Multi-worker note: see ``upsert`` -- buffered tombstones are
        process-local until index_done_callback() runs.

        Args:
            ids (list[str]): List of document IDs to be deleted from storage

        Returns:
            None
        """

    async def delete_by_cache_types(self, cache_types: set[str]) -> int:
        """Delete every LLM-cache row of the named types; return how many.

        Only meaningful on the ``llm_response_cache`` namespace. A row matches
        exactly when ``cache_key_has_type(key, cache_types)`` holds: its key
        parses as ``{mode}:{cache_type}:{hash}`` with a named type, whatever
        its mode; a key that does not parse is kept, and an empty set deletes
        nothing. Rows still buffered in this process count as rows.

        Rules for callers:

        * Never pass a reference-carrying type (``extract``). Those rows are
          reachable only through a chunk's ``llm_cache_list``, and only the
          destructive clear may drop them. ``LightRAG.aclear_query_cache`` is
          the supported entry point and enforces this.
        * On a deferred backend (``JsonKVStorage``, ``OpenSearchKVStorage``)
          the delete reaches memory or the buffer only. Commit it through the
          ordered ``text_chunks`` -> ``llm_response_cache`` pair, never a bare
          ``index_done_callback``: a cache commit publishes the whole
          namespace, extract rows whose references are not on disk included.
          Immediate-write backends (PG, Redis, Mongo) are durable on return.

        The default raises ``StorageCapabilityError``. Why the commit must be
        ordered: *LLM extraction cache reachability* in
        ``docs/design/PurgeRecoveryContract.md``.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not support deleting cache rows by type"
        )

    @abstractmethod
    async def is_empty(self) -> bool:
        """Check if the storage is empty

        Returns:
            bool: True if storage contains no data, False otherwise
        """

    def iter_rows(self, *, page_size: int = 200) -> AsyncIterator[dict[str, Any]]:
        """Stream every row of this namespace, a page at a time.

        The enumeration surface the configuration inventory consumes (see
        *Enumeration, and what the inventory really costs* in
        ``docs/design/ConfigurationStorageContract.md``). Rules for implementers:

        * never materialize the whole namespace -- read ``page_size`` rows per
          backend round trip and yield them as they arrive;
        * yield rows in the same shape ``get_by_id`` returns, ``_id`` included;
        * a row inserted or deleted while the scan runs may or may not be
          seen -- callers get a best-effort snapshot, not isolation;
        * raise on a backend failure rather than ending the stream early, so
          a partial listing is never mistaken for a complete one.

        The default raises ``StorageCapabilityError`` on first iteration. It
        is NOT a hot-path API: a startup path must never scan a namespace.

        Returns:
            An async iterator over row dicts. ``page_size`` bounds the rows
            fetched per round trip, not the total.
        """

        async def _unsupported() -> AsyncIterator[dict[str, Any]]:
            raise StorageCapabilityError(
                f"{type(self).__name__} does not support row enumeration"
            )
            yield {}  # pragma: no cover - makes this an async generator

        return _unsupported()


@dataclass
class BaseGraphStorage(StorageNameSpace, ABC):
    """All operations related to edges in graph should be undirected."""

    embedding_func: EmbeddingFunc

    # Whether this backend can lose an uncommitted in-memory mutation when a
    # peer commit makes it reload. ``True`` means the backend
    # holds the whole graph in process memory, commits it as one unit, and has
    # no pending buffer or redo log to replay over a reloaded snapshot -- so
    # concurrent writers on one workspace must be serialized above it.
    # ``LightRAG._admin_write_gate`` keys off this: where it is ``True`` the
    # admin graph writers take the workspace admin lock and the pipeline
    # ``busy`` reservation; where it is ``False`` (every server-backed store,
    # which has row/transaction-level concurrency of its own) only a rename, a
    # merge or an entity deletion takes the admin lock, unless a chunk-tracking
    # KV storage asks for the whole gate through
    # ``BaseKVStorage.buffers_writes_per_process``.
    #
    # ``ClassVar`` on purpose: the storage bases are dataclasses, so a bare
    # annotated attribute would become an ``__init__`` field and change the
    # constructor signature and field order of every backend.
    requires_single_writer: ClassVar[bool] = False

    def discard_uncommitted_mutations(self, reason: str) -> bool:
        """Give up in-memory graph mutations no commit has published.

        For a backend that buffers the whole graph in process memory
        (``requires_single_writer``), an operation that dies between its
        ``upsert_node`` / ``remove_nodes`` and its commit leaves those
        mutations sitting in that buffer with nothing owing anything about
        them, so the next unrelated commit publishes them -- making an
        operation that was reported as FAILED durable after the fact. Called
        by ``LightRAG._admin_write_gate`` on the one exit where the operation's
        own ``except Exception`` handlers cannot run (a cancellation, including
        the hold ceiling's), while the gate still holds the admin lock and the
        pipeline reservation, so no other writer can be mid-mutation.

        **Synchronous on purpose.** It runs on an already-cancelled task where
        every ``await`` is a place the cleanup can be interrupted a second
        time; a plain attribute write cannot be.

        Returns True when something was actually given up (worth logging),
        False when there was nothing unpublished. The default is False: a
        server-backed store commits per statement and holds no such buffer.
        """
        return False

    @abstractmethod
    async def has_node(self, node_id: str) -> bool:
        """Check if a node exists in the graph.

        Args:
            node_id: The ID of the node to check

        Returns:
            True if the node exists, False otherwise
        """

    @abstractmethod
    async def has_edge(self, source_node_id: str, target_node_id: str) -> bool:
        """Check if an edge exists between two nodes.

        Args:
            source_node_id: The ID of the source node
            target_node_id: The ID of the target node

        Returns:
            True if the edge exists, False otherwise
        """

    @abstractmethod
    async def node_degree(self, node_id: str) -> int:
        """Get the degree (number of connected edges) of a node.

        Args:
            node_id: The ID of the node

        Returns:
            The number of edges connected to the node

        **A self-loop must not be in the store, so its degree is not
        contracted.** Every LightRAG ingress refuses one -- extraction,
        ``create_relation`` via ``_reject_self_loop_relation``
        (``lightrag/utils_graph.py``), custom-KG insert -- and
        ``tools/migrate_graph_storage.py`` refuses a source graph that holds
        one, rather than dropping it and orphaning the relation's vector row.
        A self-loop
        carries no connectivity for graph retrieval, and degree is exactly the
        connectivity measure that feeds relation ``rank``, BFS truncation
        priority and ``get_popular_labels``, so an edge reaching nothing has no
        meaningful degree to report. A store still holding one holds
        invariant-violating data to be removed, not data to be ranked.

        Backends therefore use the cheapest natural query for degree and may
        answer differently from each other -- and from their own
        ``node_degrees_batch`` -- on such an edge. That divergence is
        unreachable for any graph the contract admits.

        **Do not "fix" this by filtering self-loops out of the degree
        queries.** It was implemented across all seven backends and reverted
        for cost: it takes Neo4j's ``node_degrees_batch`` off its O(1)
        ``GetDegree`` plan and onto an expand per requested node, and it turns
        OpenSearch's ``get_popular_labels`` and ``get_knowledge_graph('*')``
        into a script evaluation per document in the edge index, because
        OpenSearch cannot compare two fields with a term query. Both sit on the
        retrieval hot path. The invariant is enforced where it costs nothing --
        at the boundary -- rather than on every query.

        Edge LISTINGS are governed separately, and a self-loop IS listed there
        -- see ``get_node_edges``.
        """

    @abstractmethod
    async def edge_degree(self, src_id: str, tgt_id: str) -> int:
        """Get the total degree of an edge (sum of degrees of its source and target nodes).

        Args:
            src_id: The ID of the source node
            tgt_id: The ID of the target node

        Returns:
            The sum of the degrees of the source and target nodes
        """

    @abstractmethod
    async def get_node(self, node_id: str) -> dict[str, str] | None:
        """Get node by its ID, returning only node properties.

        Args:
            node_id: The ID of the node to retrieve

        Returns:
            A dictionary of node properties if found, None otherwise
        """

    @abstractmethod
    async def get_edge(
        self, source_node_id: str, target_node_id: str
    ) -> dict[str, str] | None:
        """Get edge properties between two nodes.

        Args:
            source_node_id: The ID of the source node
            target_node_id: The ID of the target node

        Returns:
            A dictionary of edge properties if found, None otherwise
        """

    @abstractmethod
    async def get_node_edges(self, source_node_id: str) -> list[tuple[str, str]] | None:
        """Get all edges connected to a node.

        Args:
            source_node_id: The ID of the node to get edges for

        Returns:
            A list of (source_id, target_id) tuples representing edges,
            or None if the node doesn't exist

        **The queried node is not guaranteed to come first.** NetworkX, Neo4j
        and PostgreSQL list it first; MongoDB, Memgraph and OpenSearch return
        each edge in its stored direction. Relations are undirected, so a
        caller must match the queried node on either side of the tuple.

        Three outcomes, three answers — implementations must not merge them:

        * ``[]``   — the node exists and has no relations.
        * ``None`` — the node is **confirmed absent**.
        * raise    — the backend could not answer. A transport/server error is
          neither of the above; reporting it as ``[]`` or ``None`` turns an
          unknown into a fact that callers (entity merge/dedup, graph edits)
          act on. Same rule as :meth:`BaseKVStorage.get_by_id_strict`.

        ``get_nodes_edges_batch`` cannot express the middle case (it returns a
        dict of lists) and flattens ``None`` to ``[]`` by design; callers that
        need the distinction must use this single-node form.

        **A self-loop appears ONCE** -- listed, never hidden, here and in
        ``get_nodes_edges_batch``. :meth:`node_degree` says the store must not
        hold one; this method is how a store that does is repaired, so the two
        are not in tension: a self-loop the listing hides cannot be found and
        cannot be deleted.

        Hiding it would be a data-loss bug, not a tidier contract. Entity
        deletion, entity rename, entity merge and the purge of a document's
        contributions all enumerate a node's incident edges HERE to delete or
        rewrite the matching relation rows; an edge this method omits leaves an
        orphan relation vector row behind a deleted entity, or a dangling
        endpoint behind a renamed one.

        A backend that walks its outbound and inbound matches separately must
        skip the second occurrence of ``src == tgt``, or it reports one edge
        twice. ``pgtable``, ``mongo``, ``opensearch`` and the AGE backend's
        batch form all carry that guard.

        The single-node form on the Cypher family (``neo4j``, ``memgraph``, and
        AGE) instead resolves one undirected ``(n)-[]-(m)`` match, where how
        many rows a self-loop produces is the SERVER's answer, not the query's.
        No offline test settles it, so treat those three as unverified on this
        rule rather than as compliant -- the batch forms, which issue two
        directed matches, are the ones pinned here.
        """

    async def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict]:
        """Get nodes as a batch using UNWIND

        Default implementation fetches nodes one by one.
        Override this method for better performance in storage backends
        that support batch operations.
        """
        result = {}
        for node_id in node_ids:
            node = await self.get_node(node_id)
            if node is not None:
                result[node_id] = node
        return result

    async def node_degrees_batch(self, node_ids: list[str]) -> dict[str, int]:
        """Node degrees as a batch using UNWIND

        Default implementation fetches node degrees one by one.
        Override this method for better performance in storage backends
        that support batch operations.

        **Answer every requested id.** A node with no edges gets ``0``, not a
        missing key -- an override that builds its result from aggregation
        buckets sees no bucket for such a node and drops it unless it seeds the
        dict first. Callers then need no "absent means zero" rule of their own,
        and the batch agrees with :meth:`node_degree` on an isolated node.
        """
        result = {}
        for node_id in node_ids:
            degree = await self.node_degree(node_id)
            result[node_id] = degree
        return result

    async def edge_degrees_batch(
        self, edge_pairs: list[tuple[str, str]]
    ) -> dict[tuple[str, str], int]:
        """Edge degrees as a batch using UNWIND also uses node_degrees_batch

        Default implementation calculates edge degrees one by one.

        **Override this on any backend whose ``node_degree`` is a round trip.**
        The default is not merely "slower": it is two AWAITED ``node_degree``
        calls per pair, issued serially, and retrieval hands it the whole
        incident-edge set of the top entities rather than ``top_k`` of them --
        so a single query became thousands of sequential requests on the
        backends that inherited it. Overriding is eight lines: collect the
        DISTINCT endpoint ids, resolve them with one ``node_degrees_batch``,
        sum per pair (``pgtable_impl`` and ``opensearch_impl`` both carry the
        same shape). Doing so also takes the scalar ``node_degree`` off the
        retrieval path entirely.
        """
        result = {}
        for src_id, tgt_id in edge_pairs:
            degree = await self.edge_degree(src_id, tgt_id)
            result[(src_id, tgt_id)] = degree
        return result

    async def get_edges_batch(
        self, pairs: list[dict[str, str]]
    ) -> dict[tuple[str, str], dict]:
        """Get edges as a batch using UNWIND

        Default implementation fetches edges one by one.
        Override this method for better performance in storage backends
        that support batch operations.
        """
        result = {}
        for pair in pairs:
            src_id = pair["src"]
            tgt_id = pair["tgt"]
            edge = await self.get_edge(src_id, tgt_id)
            if edge is not None:
                result[(src_id, tgt_id)] = edge
        return result

    async def get_nodes_edges_batch(
        self, node_ids: list[str]
    ) -> dict[str, list[tuple[str, str]]]:
        """Get nodes edges as a batch using UNWIND

        Default implementation fetches node edges one by one.
        Override this method for better performance in storage backends
        that support batch operations.
        """
        result = {}
        for node_id in node_ids:
            edges = await self.get_node_edges(node_id)
            result[node_id] = edges if edges is not None else []
        return result

    async def get_ranked_edges_batch(
        self, node_ids: list[str], limit: int | None
    ) -> tuple[list[tuple[str, str, int]], int]:
        """Top edges touching ``node_ids`` and the distinct edge count before the cut.

        Each edge is ``(src, tgt, rank)`` with the pair sorted, ordered by rank
        descending, at most ``limit`` of them (``None`` keeps all). Within one
        rank the order, and so which edges the cut keeps, is up to the backend;
        this default sorts by pair. ``rank`` must equal ``edge_degrees_batch``
        for the pair. Override this to cut inside the storage.
        """
        edges_by_node = await self.get_nodes_edges_batch(node_ids)
        pairs = {
            tuple(sorted(edge))
            for node_id in node_ids
            for edge in edges_by_node.get(node_id) or []
        }
        ranks = await self.edge_degrees_batch(list(pairs)) if pairs else {}
        ranked = sorted(
            ((src, tgt, ranks.get((src, tgt), 0)) for src, tgt in pairs),
            key=lambda e: (-e[2], e[0], e[1]),
        )
        return (ranked if limit is None else ranked[:limit]), len(ranked)

    @abstractmethod
    async def upsert_node(self, node_id: str, node_data: dict[str, str]) -> None:
        """Insert a new node or update an existing node in the graph.

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Attribute contract (applies to ``upsert_edge`` and the batch variants
        too):
            Every value must be a storable scalar -- ``str``
            (XML-compatible), ``int``, finite ``float``, or ``bool``. Nothing
            else: no nested containers, and no ``None``. Attribute names must
            not contain ``"."`` or start with ``"$"``.

            This is the intersection of what the registered backends can carry,
            and callers are responsible for it because the backends disagree on
            what happens when it is violated. The same non-scalar is refused by
            the Neo4j driver, stored verbatim by MongoDB and by
            PostgreSQL's ``jsonb`` column, and fatal to GraphML serialization;
            ``None`` deletes the property on the Cypher backends but is a hard
            error on NetworkX. ``lightrag.utils.validate_graph_attributes``
            is the shared enforcement point -- prefer it over re-deriving the
            rule per backend.

            This is a **caller** contract, enforced where input enters the
            system. An implementation should reject only what *it* cannot store,
            which may be less: ``NetworkXStorage`` accepts ``NaN`` and integers
            past int64 because GraphML round-trips them, even though the Neo4j
            driver cannot pack either.

            That asymmetry is deliberate, and the reason is the same for names
            and values. Every rewrite path (entity edit, rename, merge,
            extraction rebuild) spreads a fetched object's stored attributes back
            into the upsert payload, and a workspace can already hold values or
            names that predate this contract -- the manual edit API accepted
            anything before its field allowlist landed. An implementation that
            enforced the full contract on a rewrite would make those objects
            permanently unmodifiable, gaining nothing it could not already store.
            So: ``lightrag.utils.graph_attribute_value_rejection`` at the
            ingress, ``xml_attribute_value_rejection`` (or the equivalent for
            that store) inside it.

        Args:
            node_id: The ID of the node to insert or update
            node_data: A dictionary of node properties
        """

    async def upsert_nodes_batch(self, nodes: list[tuple[str, dict[str, str]]]) -> None:
        """Insert or update multiple nodes in a single batch call.

        Default implementation falls back to calling upsert_node() serially.
        Override in storage backends that support native batch operations for
        better performance when importing large knowledge graphs.

        Args:
            nodes: List of (node_id, node_data) tuples.
        """
        for node_id, node_data in nodes:
            await self.upsert_node(node_id, node_data=node_data)

    async def has_nodes_batch(self, node_ids: list[str]) -> set[str]:
        """Check existence of multiple nodes in a single batch call.

        Default implementation falls back to calling has_node() serially.
        Override in storage backends that support native batch operations for
        better performance when importing large knowledge graphs.

        Args:
            node_ids: List of node IDs to check.

        Returns:
            Set of node_ids that exist in the graph.
        """
        existing: set[str] = set()
        for node_id in node_ids:
            if await self.has_node(node_id):
                existing.add(node_id)
        return existing

    async def upsert_edges_batch(
        self, edges: list[tuple[str, str, dict[str, str]]]
    ) -> None:
        """Insert or update multiple edges in a single batch call.

        Default implementation falls back to calling upsert_edge() serially.
        Override in storage backends that support native batch operations for
        better performance when importing large knowledge graphs.

        Args:
            edges: List of (source_node_id, target_node_id, edge_data) tuples.
        """
        for source_node_id, target_node_id, edge_data in edges:
            await self.upsert_edge(source_node_id, target_node_id, edge_data=edge_data)

    @abstractmethod
    async def upsert_edge(
        self, source_node_id: str, target_node_id: str, edge_data: dict[str, str]
    ) -> None:
        """Insert a new edge or update an existing edge in the graph.

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            source_node_id: The ID of the source node
            target_node_id: The ID of the target node
            edge_data: A dictionary of edge properties
        """

    @abstractmethod
    async def delete_node(self, node_id: str) -> None:
        """Delete a node from the graph.

        Important notes for in-memory storage:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            node_id: The ID of the node to delete
        """

    @abstractmethod
    async def remove_nodes(self, nodes: list[str]):
        """Delete multiple nodes

        Important notes:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            nodes: List of node IDs to be deleted
        """

    @abstractmethod
    async def remove_edges(self, edges: list[tuple[str, str]]):
        """Delete multiple edges

        Important notes:
        1. Changes will be persisted to disk during the next index_done_callback
        2. Only one process should updating the storage at a time before index_done_callback,
           KG-storage-log should be used to avoid data corruption

        Args:
            edges: List of edges to be deleted, each edge is a (source, target) tuple
        """

    @abstractmethod
    async def get_all_labels(self) -> list[str]:
        """Get all labels(entity names) in the graph.
        Do not use this method for large graph, use get_popular_labels or search_labels instead.

        Returns:
            A list of all node labels in the graph, sorted alphabetically
        """

    async def iter_labels(self, batch_size: int) -> AsyncIterator[list[str]]:
        """Yield all graph labels in bounded batches.

        Whole-graph maintenance tools use this instead of ``get_all_labels`` so
        their client-side memory does not grow with the graph. Backends must
        override this method with native cursor, keyset, or in-memory graph
        iteration; the default fails closed because collecting
        ``get_all_labels`` and slicing it would violate that contract.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not support bounded label iteration"
        )
        yield []  # pragma: no cover - make this an async generator

    @abstractmethod
    async def get_knowledge_graph(
        self, node_label: str, max_depth: int = 3, max_nodes: int = 1000
    ) -> KnowledgeGraph:
        """
        Retrieve a connected subgraph of nodes where the label includes the specified `node_label`.

        Args:
            node_label: Label(entity name) of the starting node，* means all nodes
            max_depth: Maximum depth of the subgraph, Defaults to 3
            max_nodes: Maximum nodes to return, Defaults to 1000 (BFS if possible)

        Returns:
            KnowledgeGraph object containing nodes and edges, with an is_truncated flag
            indicating whether the graph was truncated due to max_nodes limit

        Ranks by node degree, descending, and **ties break on the label,
        ascending** — the same tie-break :meth:`get_popular_labels` documents,
        for the same reason. Degree alone does not order a real graph: leaf
        entities of degree 1 or 2 outnumber everything else, so the ``max_nodes``
        cutoff almost always lands inside a band of equal-degree entities, and
        whatever orders that band decides which nodes the caller ever sees.
        Left to the backend's natural order that is node INSERTION order (a
        stable sort in Python, an unconstrained plan order in SQL/Cypher), so
        re-ingesting the same corpus with the documents in a different order
        returned a different graph at the same ``max_nodes`` — the defect fixed
        for ``get_popular_labels`` first, then here.

        Order the labels by code point (SQL ``COLLATE "C"``, not a locale
        collation) so every backend agrees with Python's ``str`` comparison.

        **Scope: the ``*`` whole-graph ranking.** The non-wildcard path -- BFS
        expansion from a start ``node_label`` -- is deliberately NOT bound by
        it, and a backend that admits same-depth nodes in traversal order there
        is compliant. Only one level of that path could ever be affected: once
        ``max_nodes`` is filled no deeper level contributes a node at all, so
        the rule would decide nothing beyond which same-depth neighbours of the
        single straddling level survive.

        Buying that decision is not worth its price. The only caller is the
        graph view (``GET /graphs``), whose consumer treats ``nodes`` and
        ``edges`` as sets: the WebUI recomputes each node's degree from the
        returned edges to size it and never reads the order a backend produced.
        Against that, ranking a level requires seeing the whole level AND its
        global degrees before the cap, which on a graph database costs the
        traversal's early exit (the cap can no longer stop the expansion), a
        degree count over the entire reached neighbourhood, and -- once the
        surviving set is no longer the traversal's own subgraph -- a second,
        unbounded relationship match to rebuild the edges. Those are real
        query-plan costs paid on every truncated view, in exchange for a
        marginally better neighbour choice in one level that the consumer
        cannot distinguish.

        Level-internal admission order is therefore backend-defined. Backends
        where the ranking is a local sort pay approximately nothing and do
        apply it: :class:`~lightrag.kg.networkx_impl.NetworkXStorage` and
        :class:`~lightrag.kg.pgtable_impl.PGTableGraphStorage` order every
        level, while ``MongoGraphStorage`` (default ``bidirectional`` mode) and
        :class:`~lightrag.kg.opensearch_impl.OpenSearchGraphStorage` rank the
        level straddling the cap, gated on overflow so a subgraph that fits
        pays nothing at all. Neo4j, Memgraph and ``PGGraphStorage`` (Apache AGE)
        admit in traversal order. A new backend should rank its levels where
        its query language makes that free, and is under no obligation to
        reshape a traversal to achieve it.
        This is a resolved decision, not an outstanding gap.

        **Known deviation -- PGGraphStorage (Apache AGE)** ranks the ``*`` view
        on ``degree DESC, v.id ASC``, the internal vertex id, not the label.
        Selecting only ``v.id`` lets the vertex scan be index-only; the label
        lives in the vertex ``properties``, so ordering on it forces a full heap
        read (~1.5x buffers, ~25% wall clock on a 200k-vertex/600k-edge graph),
        and no index removes that -- the ORDER BY leads with an aggregate
        computed from the edge table. The id is an insertion counter, so that
        backend's view is stable for a given database but still varies with
        ingestion order across databases holding the same graph, and its
        :meth:`get_popular_labels` (which DOES order by label) can disagree with
        its graph view at the same cutoff. Every other backend orders its ``*``
        ranking on the label; do not copy the deviation into a new one.

        **OpenSearchGraphStorage** ranks from one terms aggregation over an
        ``endpoints`` field holding both ids of each edge document, so the
        candidate set is the global top by undirected degree. An index whose
        ``endpoints`` backfill has not completed keeps the older union of two
        per-field aggregations, which omits an entity whose in- and out-degree
        both fall outside their respective top-N; and on a multi-shard index
        the bucket counts keep the usual terms-aggregation error. See
        docs/design/OpenSearchDegreeRanking.md.

        This constrains WHICH nodes survive truncation, not the order of
        :class:`KnowledgeGraph.nodes` in the response — implementations
        materialize that list from a dict or a subgraph view, and callers that
        need a specific presentation order must sort it themselves.
        """

    @abstractmethod
    async def get_all_nodes(self) -> list[dict]:
        """Get all nodes in the graph.

        Returns:
            A list of all nodes, where each node is a dictionary of its properties
            (Edge is bidirectional for some storage implementation; deduplication must be handled by the caller)
        """

    @abstractmethod
    async def get_all_edges(self) -> list[dict]:
        """Get all edges in the graph.

        Returns:
            A list of all edges, where each edge is a dictionary of its properties
        """

    async def iter_edges(self, batch_size: int) -> AsyncIterator[list[dict]]:
        """Yield all graph edges in bounded batches.

        The returned dictionaries follow ``get_all_edges`` and carry
        ``source`` and ``target``. See :meth:`iter_labels` for the fail-closed
        compatibility rule.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not support bounded edge iteration"
        )
        yield []  # pragma: no cover - make this an async generator

    @abstractmethod
    async def get_popular_labels(self, limit: int = 300) -> list[str]:
        """Get popular labels(entity names) by node degree (most connected entities)

        Args:
            limit: Maximum number of labels to return

        Returns:
            List of labels sorted by degree (highest first)

        Ranks the WHOLE node set: an isolated (degree-0) entity ranks last, but
        it still ranks. Implementations that derive degrees from their edge
        store must therefore not let a node absent from that store fall out of
        the result. Ties break on the label, ascending.

        The expected shape is two phases, because the second one almost never
        runs. Rank the entities that HAVE edges first — the cheap path, and any
        graph with more than ``limit`` connected entities fills every slot there
        — then top the result up from the isolated entities only when that comes
        up short. The top-up is bounded by the shortfall (never more than
        ``limit`` rows), which is what keeps it affordable even where it means a
        sequential scan of the node store. Coming up short also means the
        connected set is now known in full, so every remaining entity is
        isolated by definition.

        Driving the whole ranking off the node store instead is simpler to
        write and gives the same answer, but it pays a full pass over the nodes
        on every call — on a large graph, to produce a result the first phase
        already had.

        The result is best-effort about the reverse direction: a backend that
        derives degrees from its edge store MAY also surface an id that has
        edges but no node document. Only a data-quality defect produces one —
        the write paths materialize both endpoints of every edge — and
        confirming every ranked id against the node store would cost a join or
        an extra round trip on a hot, interactive endpoint. Callers must
        therefore tolerate a returned label whose :meth:`get_node` comes back
        empty, rather than assume every label resolves.

        An empty list means the graph holds no entities. A backend error MUST
        raise instead — ``/graph/label/popular`` renders both, and the two are
        indistinguishable to the user once the error is swallowed.
        """

    @abstractmethod
    async def search_labels(self, query: str, limit: int = 50) -> list[str]:
        """Search labels(entity names) with fuzzy matching

        Args:
            query: Search query string
            limit: Maximum number of results to return

        Returns:
            List of matching labels sorted by relevance

        As with :meth:`get_popular_labels`, an empty list means "nothing
        matched" — a backend error MUST raise rather than return it. A blank
        query is a real empty result, not an error.
        """


class DocStatus(str, Enum):
    """Document processing status.
    Pipeline order: PENDING -> PARSING -> ANALYZING (optional) -> PROCESSING -> PROCESSED | FAILED.
    PREPROCESSED is deprecated, kept for backward compatibility.
    """

    PENDING = "pending"
    PARSING = "parsing"  # Phase 1: content extraction (parse_native/mineru/docling)
    ANALYZING = "analyzing"  # Phase 2: multimodal analysis (VLM)
    PROCESSING = "processing"  # Phase 3: entity/relation extraction
    PREPROCESSED = "preprocessed"  # Deprecated: use ANALYZING in new pipeline
    PROCESSED = "processed"
    FAILED = "failed"
    DELETING = "deleting"  # User-driven deletion recovery; never ingestion work.


@dataclass
class DocProcessingStatus:
    """Document processing status data structure"""

    content_summary: str
    """First 100 chars of document content, used for preview"""
    content_length: int
    """Total length of document"""
    file_path: str
    """Canonical basename of the document.

    Always a hint-stripped basename (e.g. ``abc.docx``) or the literal
    ``"unknown_source"`` sentinel; never carries directory components or
    parser ``[hint]`` segments. UI display, filename-based dedup, and
    citation paths all share this value. Duplicate-attempt rows deliberately
    reuse the primary document's basename, so this field is not a unique key
    and does not by itself prove ownership of a physical source file.
    """
    status: DocStatus
    """Current processing status"""
    created_at: str
    """ISO format timestamp when document was created"""
    updated_at: str
    """ISO format timestamp when document was last updated"""
    track_id: str | None = None
    """Tracking ID for monitoring progress"""
    chunks_count: int | None = None
    """Number of chunks after splitting, used for processing"""
    chunks_list: list[str] | None = field(default_factory=list)
    """List of chunk IDs associated with this document, used for deletion"""
    error_msg: str | None = None
    """Error message if failed"""
    metadata: dict[str, Any] = field(default_factory=dict)
    """Additional metadata"""
    multimodal_processed: bool | None = field(default=None, repr=False)
    content_hash: str | None = None
    """Content fingerprint: MD5 of the normalized text, or SHA-256 when the
    document's sidecar drawings are hashed with it.

    ``incomplete:<doc_id>`` marks a parse that dropped an embedded image; it
    matches no other document, so content dedup is skipped.

    Used together with file_path basename for duplicate detection. Empty for
    pending_parse records whose content has not been extracted yet.
    """
    """Internal field: indicates if multimodal processing is complete. Not shown in repr() but accessible for debugging."""

    def __post_init__(self):
        """
        Handle status conversion based on multimodal_processed field.

        Business rules:
        - If multimodal_processed is False and status is PROCESSED,
          then change status to PREPROCESSED
        - The multimodal_processed field is kept (with repr=False) for internal use and debugging
        """
        # Apply status conversion logic
        if self.multimodal_processed is not None:
            if (
                self.multimodal_processed is False
                and self.status == DocStatus.PROCESSED
            ):
                self.status = DocStatus.PREPROCESSED

    @classmethod
    def from_stored(cls, data: dict[str, Any]) -> "DocProcessingStatus":
        """Construct from a stored doc_status row, ignoring undeclared fields.

        Producers evolve independently of this schema: RAG-Anything writes
        ``scheme_name``/``multimodal_content``, other LightRAG versions write
        fields an installed release does not declare yet (or no longer does).
        ``DocProcessingStatus(**row)`` raises ``TypeError`` on any such field,
        which makes every read path treat the row as malformed and drop it
        from listings — the document silently disappears from the WebUI and
        the API even though its record is intact (HKUDS/RAG-Anything#73).

        Extra fields are ignored for construction only; the stored row is
        not modified. A *missing required* field still raises ``TypeError``
        — tolerance is strictly for extras, not for malformed rows.
        """
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


class CursorPosition:
    """Sealed three-state cursor for stable keyset sweeps.

    Exactly three shapes exist: the :data:`CURSOR_START` singleton, the
    :data:`CURSOR_END` singleton, and :class:`CursorAfter` (an opaque,
    backend-defined continuation token). ``page.next_position is CURSOR_END``
    is the ONLY termination signal — an empty ``docs`` dict is not (a page
    may be fully filtered yet not exhausted).
    """

    __slots__ = ()


class _CursorSentinel(CursorPosition):
    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        self._name = name

    def __repr__(self) -> str:  # pragma: no cover - trivial
        return self._name


CURSOR_START = _CursorSentinel("CURSOR_START")
"""Begin a sweep from the smallest ``(created_at, id)`` key."""

CURSOR_END = _CursorSentinel("CURSOR_END")
"""The sweep is exhausted; no further page exists."""


@dataclass(frozen=True)
class CursorAfter(CursorPosition):
    """Opaque continuation token: resume strictly after the last CONSUMED
    underlying record (see the consumed-position contract on
    :meth:`DocStatusStorage.get_docs_by_statuses_page`)."""

    opaque: str


@dataclass(frozen=True)
class DocSchedulingRecord:
    """Lightweight scheduling projection of a doc_status row.

    Deliberately excludes ``chunks_list``, large ``metadata`` blobs and full
    error text so a page of records stays O(page_size × small constant) —
    the pipeline hydrates full records per-document only when it actually
    routes one.
    """

    id: str
    status: DocStatus
    created_at: str
    updated_at: str
    file_path: str | None
    track_id: str | None
    has_custom_chunk_journal: bool
    """True when doc_status.metadata carries the custom-chunk patch journal —
    such rows belong to scan/custom-chunk recovery, not ordinary routing."""


@dataclass(frozen=True)
class DocStatusPage:
    """One page of a stable keyset sweep.

    ``next_position is CURSOR_END`` terminates the sweep; any other value
    (including with an empty ``docs``) means "call again".
    """

    docs: dict[str, DocSchedulingRecord]
    next_position: CursorPosition


@dataclass(frozen=True)
class SourceAbsent:
    """No primary candidate exists for the canonical source key."""


@dataclass(frozen=True)
class SourceUnique:
    """Exactly one primary (non-duplicate) candidate for the canonical source
    key; ``doc_id`` is the identity every subsequent operation must use."""

    doc_id: str
    doc: DocSchedulingRecord


@dataclass(frozen=True)
class SourceConflict:
    """Two or more primary candidates share the canonical source key.

    Scan must not enqueue, delete, or archive — the job surfaces a repair
    request instead. ``candidate_count`` is ``None`` when the backend only
    proved "at least two" (via two samples) without a cheap exact count.
    ``sample_doc_ids`` uses a fixed upper bound — never materialize the whole
    conflicting set into memory.
    """

    candidate_count: int | None
    sample_doc_ids: tuple[str, ...]


# doc_id is the sole identity for records and downstream processing; the
# canonical source key (a physical basename) only locates candidate rows and
# is NOT assumed globally unique (custom-id inserts, legacy ids and historical
# basename collisions can all share one basename).
SourceResolution = SourceAbsent | SourceUnique | SourceConflict


@dataclass(frozen=True)
class SourceConflictSummary:
    """One conflicting canonical source key with a bounded candidate sample."""

    canonical_source_key: str
    candidate_count: int | None
    sample_doc_ids: tuple[str, ...]


@dataclass(frozen=True)
class SourceConflictPage:
    """One page of the source-conflict listing (bounded projection)."""

    conflicts: tuple[SourceConflictSummary, ...]
    next_position: CursorPosition


@dataclass(frozen=True)
class SourceConflictRepairResult:
    """Outcome of a source-conflict repair, dry-run or committed.

    ``fingerprint`` is a deterministic digest over the candidate doc IDs in
    stable sort order — the CAS token an operator echoes back on commit so a
    concurrent change to the candidate set fails the repair instead of being
    silently overwritten. ``demoted_sample_doc_ids`` is a bounded sample of
    the rows that would be (dry-run) or were (commit) marked
    ``metadata.is_duplicate=true``; content is never deleted.
    """

    canonical_source_key: str
    primary_doc_id: str
    candidate_count: int
    fingerprint: str
    demoted_sample_doc_ids: tuple[str, ...]
    committed: bool


@dataclass
class DocStatusStorage(BaseKVStorage, ABC):
    """Base class for document status storage.

    All backends are first-party and MUST implement the bounded scheduling +
    strict-read API (``get_docs_by_statuses_page`` / ``get_docs_by_ids`` /
    ``resolve_doc_source_strict``) — these are ``@abstractmethod`` so a backend
    missing any of them cannot instantiate. There is no degraded fallback and
    no capability flag: instantiability IS the capability guarantee.
    """

    @staticmethod
    def resolve_status_filter_values(
        status_filter: DocStatus | None = None,
        status_filters: list[DocStatus] | None = None,
    ) -> set[str] | None:
        """Normalize single- and multi-status filters into comparable values.

        `status_filters` takes precedence over `status_filter`. Empty multi-status
        filters are treated as no filter for backward-compatible request handling.
        """
        if status_filters:
            return {status.value for status in status_filters}
        if status_filter is not None:
            return {status_filter.value}
        return None

    @abstractmethod
    async def get_status_counts(self) -> dict[str, int]:
        """Get counts of documents in each status"""

    @abstractmethod
    async def get_docs_by_statuses(
        self, statuses: list[DocStatus], strict: bool = False
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents matching any of the given statuses.

        ``strict`` selects the completeness contract:

        * ``strict=False`` (default) — best-effort read for UI/listing paths:
          a record that fails to deserialize is logged and skipped, and a
          backend MAY return what it collected before a transport error.
        * ``strict=True`` — scheduling control-plane contract: the result is
          COMPLETE or the call raises.  Implementations must propagate any
          transport/pagination failure, any incomplete response structure and
          any record that cannot be converted to
          :class:`DocProcessingStatus` — a partial result silently consumed
          by the pipeline supervisor would strand the missed documents (the
          caller has already consumed its wake-up signal).  A legitimately
          empty result (nothing matches, index/collection not created yet)
          is complete and returns ``{}``.
        """

    @abstractmethod
    async def get_docs_by_track_id(
        self, track_id: str
    ) -> dict[str, DocProcessingStatus]:
        """Get all documents with a specific track_id"""

    @abstractmethod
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
            status_filter: Legacy single-status filter, ignored when status_filters is set
            status_filters: Filter by multiple document statuses, None for all statuses
            page: Page number (1-based)
            page_size: Number of documents per page (10-200)
            sort_field: Field to sort by ('created_at', 'updated_at', 'id')
            sort_direction: Sort direction ('asc' or 'desc')

        Returns:
            Tuple of (list of (doc_id, DocProcessingStatus) tuples, total_count)
        """

    @abstractmethod
    async def get_all_status_counts(self) -> dict[str, int]:
        """Get counts of documents in each status for all documents

        Returns:
            Dictionary mapping status names to counts
        """

    @abstractmethod
    async def get_doc_by_file_path(self, file_path: str) -> dict[str, Any] | None:
        """Get document by file path

        Args:
            file_path: The file path to search for

        Returns:
            dict[str, Any] | None: Document data if found, None otherwise
            Returns the same format as get_by_ids method
        """

    @abstractmethod
    async def get_doc_by_file_basename(
        self, basename: str
    ) -> tuple[str, dict[str, Any]] | None:
        """Get document by canonical file basename.

        Used for filename-based deduplication. Callers must pass the canonical
        basename; storage implementations only compare against the canonical
        ``file_path`` persisted by the business layer.

        Args:
            basename: The filename basename to search for (e.g. "report.pdf").

        Returns:
            (doc_id, doc_data) when a matching record exists, otherwise None.
        """

    @abstractmethod
    async def get_doc_by_content_hash(
        self, content_hash: str, *, exclude_doc_id: str | None = None
    ) -> tuple[str, dict[str, Any]] | None:
        """Get a document by its content_hash field.

        Used for content-hash deduplication of full documents.

        **Fail-closed (MUST).** ``None`` means "CONFIRMED no such row". Query,
        transport and decode failures, and a backend that cannot answer (an
        index not ready or vanished), MUST raise — never return ``None``. The
        callers act on ``None`` destructively: enqueue treats it as "not a
        duplicate" and admits the document, and the post-parse check lets a full
        ingestion proceed, so a swallowed failure mints duplicate rows and
        duplicate graph contributions.

        **Deterministic (MUST).** With several matching rows, return the
        EARLIEST by ``(created_at, id)``. The winner is persisted as
        ``original_doc_id`` on the duplicate's row, so an arbitrary "first row
        the index/scan reached" would make that attribution vary between runs
        over identical data. Backends without a content_hash index scan
        regardless and must track the minimum rather than return on first hit.

        Args:
            content_hash: The content hash value to search for.
            exclude_doc_id: Skip this id, content-hash duplicate markers, and
                duplicate rows pointing back to this id. A source-conflict
                repair retains the demoted document's content, so it remains
                a holder for other callers. Apply these exclusions before
                selecting the earliest match. With no id, include all rows.
                The reason for each exclusion and the per-backend mechanism
                are in ``docs/design/ContentHashHolderSelection.md``.

                This keyword was added to an already-abstract method, so a
                subclass carrying the older ``(self, content_hash)`` signature
                raises ``TypeError`` when the dedup path passes it. That is
                subsumed by the scheduling API (``get_docs_by_statuses_page`` /
                ``get_docs_by_ids`` / ``resolve_doc_source_strict``) being
                abstract with no fallback in the same release: such a subclass
                cannot be instantiated at all, and fails at construction naming
                the methods it is missing.

        Returns:
            (doc_id, doc_data) when a matching record exists, otherwise None.
        """

    @staticmethod
    def _skip_hash_marker(row: dict[str, Any], exclude_doc_id: str | None) -> bool:
        """Whether this duplicate record must be skipped by the dedup lookup.

        A source-conflict repair writes no ``duplicate_kind``, so the rows it
        demotes stay holders for every caller but the primary they point at.
        """
        metadata = row.get("metadata")
        return (
            exclude_doc_id is not None
            and isinstance(metadata, dict)
            and bool(metadata.get("is_duplicate"))
            and (
                metadata.get("duplicate_kind") == "content_hash"
                or metadata.get("original_doc_id") == exclude_doc_id
            )
        )

    # ------------------------------------------------------------------
    # Memory-bounding scheduling API (Phase 1). The paging / batch / source
    # methods are ``@abstractmethod`` — every (first-party) backend MUST
    # implement them with bounded / fail-closed behaviour; there is no
    # degraded base fallback. ``count`` / ``update`` / conflict-repair keep a
    # concrete base default.
    # ------------------------------------------------------------------

    @staticmethod
    def _scheduling_record_from_raw(
        doc_id: str, raw: dict[str, Any]
    ) -> DocSchedulingRecord:
        """Project a raw doc_status dict into the lightweight scheduling record.

        Used by base-default paths that only have the persisted dict (e.g. the
        legacy-delegating source resolver). ``status`` may already be a
        :class:`DocStatus` or its string value.
        """
        status_val = raw.get("status")
        status = (
            status_val if isinstance(status_val, DocStatus) else DocStatus(status_val)
        )
        metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
        return DocSchedulingRecord(
            id=doc_id,
            status=status,
            created_at=raw.get("created_at") or "",
            updated_at=raw.get("updated_at") or "",
            file_path=raw.get("file_path"),
            track_id=raw.get("track_id"),
            has_custom_chunk_journal=isinstance(
                metadata.get(CUSTOM_CHUNK_PATCH_METADATA_KEY), dict
            ),
        )

    @abstractmethod
    async def get_docs_by_statuses_page(
        self,
        statuses: list[DocStatus],
        *,
        limit: int,
        position: CursorPosition = CURSOR_START,
        strict: bool = False,
    ) -> DocStatusPage:
        """Read one page of a stable keyset sweep over the given statuses.

        Contract (every backend MUST implement this as a true bounded sweep):

        * **Sort (MUST)**: ``(created_at ASC, id ASC)`` keyset order across
          ALL requested statuses combined (per-status keysets merged with a
          bounded k-way merge where the backend cannot sort natively).
          Live-view: the sweep observes concurrent writes; no snapshot
          isolation is claimed. Termination is ``next_position is
          CURSOR_END`` — never an empty ``docs``.
        * **Immutable sort key**: ``created_at`` is written once at record
          creation and preserved by every later transition
          (``update_doc_status_fields`` refuses it) so a record can never move
          underneath a sweep. Where the backend indexes a missing/NULL
          ``created_at`` at all, that bucket must stay reachable across page
          boundaries via bucket-aware resume rather than becoming permanently
          unreachable behind a real-timestamp cursor. Note that such a row can
          never be RETURNED: ``DocSchedulingRecord`` requires ``created_at``, so
          a strict page raises on it (complete-or-raise) and a relaxed page
          consumes-and-skips it so the cursor still advances. Only legacy rows
          and external edits reach that state — every write path stamps the
          field. Pinned for all five backends in
          ``tests/kg/test_doc_status_scheduling_contract.py``.
        * **Consumed-position advance**: ``next_position`` advances past the
          last CONSUMED underlying record — records returned to the caller
          plus records read and dropped by filtering are consumed; a record
          prefetched for merging but NOT returned because the page filled is
          NOT consumed (or must be encoded into the opaque cursor and returned
          first on the next page). A fully-filtered page therefore advances
          the cursor without terminating, never re-reads in place, and never
          skips a prefetched head. With multiple statuses the opaque cursor
          tracks each status stream's own consumed position.
        * ``strict=True``: the page is complete or the call raises — on an
          internal partial failure the implementation must raise WITHOUT
          returning partial docs or a new cursor. All scheduling/control-plane
          callers pass ``strict=True`` explicitly.
        """

    @abstractmethod
    async def get_docs_by_ids(
        self,
        doc_ids: Sequence[str],
        *,
        strict: bool = False,
    ) -> dict[str, DocSchedulingRecord]:
        """Batch strict read of scheduling records by doc id.

        Contract (every backend MUST implement it as a true batch strict read):

        * The returned mapping contains ONLY ids confirmed to exist; a missing
          id may be omitted, but the backend must have positively confirmed
          its absence.
        * With ``strict=True`` any transport/server/chunking error fails the
          WHOLE call — the implementation must not return a partial mapping
          and let the feeder treat un-returned ids as stale.
        * Results use the lightweight projection (no chunks / full content).
        """

    @abstractmethod
    async def get_full_docs_by_ids(
        self,
        doc_ids: Sequence[str],
        *,
        strict: bool = False,
    ) -> dict[str, DocProcessingStatus]:
        """Batch hydration of FULL doc_status records by doc id.

        The scheduling page (:meth:`get_docs_by_statuses_page`) yields the
        lightweight :class:`DocSchedulingRecord` projection — only enough to
        order, bound and filter a sweep. The scheduler hydrates the survivors
        of ONE page into full :class:`DocProcessingStatus` rows through this
        method right before routing them, so memory stays O(page_size) while
        the consistency validator and the parse/analyze/process workers still
        see every field they need (``content_summary`` / ``content_length`` /
        ``chunks_list`` / ``metadata`` / ...).

        Contract (every backend MUST implement it as a true batch read reusing
        the SAME raw → :class:`DocProcessingStatus` normalisation as
        :meth:`get_docs_by_statuses`):

        * The returned mapping contains ONLY ids confirmed to exist; an id
          the backend positively confirms absent (deleted, or its row no
          longer decodes) may be omitted — a benign race, since a doc that
          vanished between the page and its hydration is simply no longer
          routable.
        * With ``strict=True`` any transport/server/decode error fails the
          WHOLE call — the implementation must not return a partial mapping
          (the scheduler cannot distinguish "gone" from "unread" on a
          partial, and a silently short page would strand the missing docs in
          PENDING). All scheduling/control-plane callers pass ``strict=True``.
        * Results are FULL :class:`DocProcessingStatus`, NOT the lightweight
          projection.
        """

    async def count_docs_by_statuses(
        self, statuses: list[DocStatus], *, strict: bool = True
    ) -> int:
        """Count documents in the given statuses, fail-closed.

        Unlike ``get_status_counts()`` implementations that swallow errors and
        report zeros, this method MUST either return an accurate count or
        raise — admission control treats an error as "refuse", never as
        "capacity available". The base implementation raises
        :class:`~lightrag.exceptions.StorageCapabilityError`; deployments that
        enable ``MAX_PENDING_DOCUMENTS`` validate support at initialization.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not implement strict "
            "count_docs_by_statuses; admission control cannot run on this "
            "backend."
        )

    async def update_doc_status_fields(
        self,
        doc_id: str,
        fields: dict[str, Any],
        *,
        missing_ok: bool = False,
    ) -> None:
        """Update only the given fields of one doc_status record.

        Contract:

        * Fields not present in ``fields`` are left untouched — this is the
          targeted alternative to read-modify-write upserts that would drag a
          huge ``chunks_list`` through memory.
        * Implementations MUST atomically maintain every secondary index
          affected by the updated fields (e.g. Redis per-status ZSETs and the
          source multimap) in the same transaction as the write.
        * ``created_at`` is an immutable sort key: passing it raises
          ``ValueError`` (see the keyset-sweep contract).
        * Unknown ``doc_id`` raises
          :class:`~lightrag.exceptions.StorageRecordNotFoundError` unless
          ``missing_ok=True`` (best-effort callers only).

        The base default performs a read-modify-write via ``get_by_id`` +
        ``upsert`` — correct but not memory-optimal; built-in backends
        override with native partial updates.
        """
        if "created_at" in fields:
            raise ValueError(
                "created_at is an immutable scheduling sort key and cannot "
                "be changed via update_doc_status_fields"
            )
        existing = await self.get_by_id(doc_id)
        if existing is None:
            if missing_ok:
                return
            raise StorageRecordNotFoundError(doc_id)
        merged = {**existing, **fields}
        merged.pop("_id", None)
        await self.upsert({doc_id: merged})

    @abstractmethod
    async def resolve_doc_source_strict(
        self, canonical_source_key: str
    ) -> SourceResolution:
        """Resolve a canonical source key to a typed source resolution.

        Contract (every backend MUST implement it fail-closed and
        conflict-aware):

        * Only rows with ``metadata.is_duplicate != true`` are primary
          candidates.
        * 0 candidates → :class:`SourceAbsent`; 1 → :class:`SourceUnique`;
          ≥2 → :class:`SourceConflict` (found by locating just two candidates,
          never materializing the whole conflicting set).
        * Query failure, a not-ready index, or an ambiguous state raises a
          control-plane error instead of returning ``SourceAbsent`` — scan and
          enqueue treat Absent as "confirmed new", so a swallowed failure would
          mint duplicate rows.
        """

    async def list_source_conflicts_page(
        self,
        *,
        limit: int,
        position: CursorPosition = CURSOR_START,
    ) -> SourceConflictPage:
        """List canonical source keys with more than one primary candidate.

        Operator/admin tooling for the explicit repair flow (see
        :meth:`repair_source_conflict`). The base default raises
        :class:`~lightrag.exceptions.StorageCapabilityError`; only backends
        with a real strict resolver can enumerate conflicts.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not implement "
            "list_source_conflicts_page (no strict source resolution)."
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
        """Resolve a historical multi-primary conflict, CAS-guarded.

        The system never picks a winner automatically; the operator names the
        ``primary_doc_id`` to keep. Contract for capable backends:

        * ``dry_run=True`` (default) makes no mutation and returns the bounded
          summary plus the deterministic ``fingerprint`` / ``candidate_count``.
        * On commit, the current candidate set is re-read strictly and a
          mismatch with ``expected_candidate_count`` /
          ``expected_candidate_fingerprint`` raises
          :class:`~lightrag.exceptions.SourceConflictRepairCASError` rather
          than overwriting a concurrent change — a *known* stale-token state
          (surface it as 409), distinct from its ``StorageControlPlaneError``
          parent, which means the true state is unknown (503).
        * A ``primary_doc_id`` that is not currently a primary candidate
          raises ``ValueError``; the operator must re-read the candidates.
        * The other candidates are marked ``metadata.is_duplicate=true`` with
          ``original_doc_id=primary_doc_id``; content is never deleted.

        **What this method does NOT serialize.** The storage layer holds no
        canonical-source-key lock, and no backend here can take one that also
        excludes an INSERT: a re-read plus CAS detects changes to the candidate
        rows it saw, but a brand-new primary for the same key is a phantom that
        neither a ``SELECT … FOR UPDATE`` (PostgreSQL), a snapshot transaction
        (MongoDB) nor a non-transactional re-scan (Redis, OpenSearch) can block.
        Serializing repair against enqueue is therefore the CALLER's job:
        ``lightrag.tools.source_conflict_repair.source_conflict_repair_lock``
        holds a ``get_storage_keyed_lock`` on the canonical source key (so
        concurrent repairs of one key serialize, and so does the processing
        stage's duplicate marking, which takes that same lock) plus the
        workspace's
        ``ENQUEUE_SERIALIZE_LOCK_NAMESPACE`` namespace lock, which is the one
        that actually excludes the phantom because the enqueue critical section
        (``filter_keys`` → dedup → ``upsert``) already holds it. Those locks span
        one deployment (its worker processes included), not several deployments
        sharing a database.

        ``committed=True`` accordingly means "the demotions named in this result
        were committed" — NOT "this source key is now conflict-free". A primary
        inserted mid-repair simply leaves the resolver in
        :class:`SourceConflict`, which is fail-closed (scan refuses to classify,
        nothing destructive follows) and which a fresh dry-run + commit
        resolves; repair is idempotent, so re-running is always safe.

        The base default raises
        :class:`~lightrag.exceptions.StorageCapabilityError`.
        """
        raise StorageCapabilityError(
            f"{type(self).__name__} does not implement repair_source_conflict "
            "(no strict source resolution)."
        )


class StoragesStatus(str, Enum):
    """Storages status"""

    NOT_CREATED = "not_created"
    CREATED = "created"
    INITIALIZED = "initialized"
    FINALIZED = "finalized"


@dataclass
class DeletionResult:
    """Represents the result of a deletion operation."""

    status: Literal["success", "not_found", "not_allowed", "fail"]
    doc_id: str
    message: str
    status_code: int = 200
    file_path: str | None = None
    """Canonical source basename; another status row may reference it too."""


# Unified Query Result Data Structures for Reference List Support


@dataclass
class QueryResult:
    """
    Unified query result data structure for all query modes.

    Attributes:
        content: Text content for non-streaming responses
        response_iterator: Streaming response iterator for streaming responses
        raw_data: Complete structured data including references and metadata
        is_streaming: Whether this is a streaming result
        llm_generated: Whether the answering LLM actually wrote this result.
            False for every result a query path produces WITHOUT calling it:
            the canned ``PROMPTS["fail_response"]`` returned when no context
            could be built, and the ``only_need_context`` / ``only_need_prompt``
            debug outputs (retrieved context and constructed prompt). Consumers
            that must label machine-written text (the WebUI's AI-content
            notice) need this distinction, and no consumer can recover it from
            the text alone.
    """

    content: Optional[str] = None
    response_iterator: Optional[AsyncIterator[str]] = None
    raw_data: Optional[Dict[str, Any]] = None
    is_streaming: bool = False
    llm_generated: bool = True

    @property
    def reference_list(self) -> List[Dict[str, str]]:
        """
        Convenient property to extract reference list from raw_data.

        Returns:
            List[Dict[str, str]]: Reference list in format:
            [{"reference_id": "1", "file_path": "/path/to/file.pdf"}, ...]
        """
        if self.raw_data:
            return self.raw_data.get("data", {}).get("references", [])
        return []

    @property
    def metadata(self) -> Dict[str, Any]:
        """
        Convenient property to extract metadata from raw_data.

        Returns:
            Dict[str, Any]: Query metadata including query_mode, keywords, etc.
        """
        if self.raw_data:
            return self.raw_data.get("metadata", {})
        return {}


@dataclass
class QueryContextResult:
    """
    Unified query context result data structure.

    Attributes:
        context: LLM context string
        raw_data: Complete structured data including reference_list
    """

    context: str
    raw_data: Dict[str, Any]

    @property
    def reference_list(self) -> List[Dict[str, str]]:
        """Convenient property to extract reference list from raw_data."""
        return self.raw_data.get("data", {}).get("references", [])
