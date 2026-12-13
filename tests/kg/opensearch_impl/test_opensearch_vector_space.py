"""Embedding-space provenance on the OpenSearch vector index.

The index name on this backend carries no model information, so an operator who
swaps to a *different model of the same dimension* silently keeps querying the
previous model's vectors — confidently wrong neighbours, detected by nothing.
The fix is a marker in the index mapping's ``_meta`` and one choke point,
``_assert_index_is_usable``, that every attach path runs.

Three of those paths exist, and on ``main`` they checked different things; the
loser of an ``indices.create`` race checked neither dimension nor model, so
which facts got verified depended on how the instance happened to arrive. That
is a bug independent of the model swap: a deployment whose workspace folds onto
the same index could mark itself ready against vectors of another dimension.

Rules pinned here (see ``docs/design/VectorSpaceProvenance.md``):

- every created index records the model and dimension it was built for;
- all three attach paths refuse a foreign embedding space, with a TYPED
  exception, because ``lightrag-rebuild-vdb`` answers it by dropping the index;
- absent evidence never refuses — an index predating the marker stays servable;
- a refused instance stays drop-capable, which is what makes the refusal
  recoverable instead of a wedge.

The doc_ids section pins the ``full_doc_id`` keyword mapping, and the filter
path read from the index mapping: cached, and re-read when a filtered search
finds nothing or the cached values would refuse.

The cluster fake is stateful on purpose: two storage instances built against
one ``FakeCluster`` really do meet on the same index, which a per-call
``AsyncMock`` cannot express.
"""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import numpy as np
import pytest

pytest.importorskip(
    "opensearchpy",
    reason="opensearchpy is required for OpenSearch storage tests",
)

from opensearchpy.exceptions import NotFoundError, RequestError  # type: ignore  # noqa: E402

from lightrag.exceptions import (  # noqa: E402
    QueryDocFilterError,
    VectorSpaceMismatchError,
)
from lightrag.kg.opensearch_impl import (  # noqa: E402
    ClientManager,
    OpenSearchVectorDBStorage,
    _FINAL_NAMESPACE_META_KEY,
    _WORKSPACE_META_KEY,
)
from lightrag.kg.vector_space import (  # noqa: E402
    VECTOR_SPACE_DIM_KEY,
    VECTOR_SPACE_MODEL_KEY,
)

pytestmark = pytest.mark.offline


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _mock_lock():
    yield


def _mock_lock_factory(*args, **kwargs):
    return _mock_lock()


@pytest.fixture(autouse=True)
def patch_locks():
    """Run initialize() without the shared-storage machinery."""
    cache: dict[tuple, asyncio.Lock] = {}

    def namespace_lock(namespace, workspace=None, enable_logging=False):
        return cache.setdefault((namespace, workspace), asyncio.Lock())

    with (
        patch(
            "lightrag.kg.opensearch_impl.get_data_init_lock",
            side_effect=_mock_lock_factory,
        ),
        patch(
            "lightrag.kg.opensearch_impl.get_namespace_lock",
            side_effect=namespace_lock,
        ),
    ):
        yield


class FakeCluster:
    """Stateful stand-in for one shared OpenSearch cluster."""

    def __init__(self):
        self.mappings: dict[str, dict] = {}
        # index.max_terms_count set on an index; the default applies otherwise.
        self.max_terms: dict[str, str] = {}
        # indices.get calls, the doc_ids filter's mapping reads.
        self.mapping_reads = 0
        # put_mapping of new fields raises this (a denied mapping write).
        self.put_properties_error: Exception | None = None

    async def exists(self, index):
        return index in self.mappings

    async def create(self, index, body=None):
        if index in self.mappings:
            raise RequestError(
                400,
                "resource_already_exists_exception",
                {"error": "resource_already_exists_exception"},
            )
        self.mappings[index] = dict((body or {}).get("mappings", {}))

    async def get_mapping(self, index):
        if index not in self.mappings:
            return {}
        return {index: {"mappings": self.mappings[index]}}

    async def get(self, index, include_defaults=False, filter_path=None):
        """``indices.get`` as the doc_ids filter reads it: the full_doc_id
        mapping and index.max_terms_count (``filter_path`` drops the rest)."""
        self.mapping_reads += 1
        if index not in self.mappings:
            raise NotFoundError(404, "index_not_found_exception", {})
        entry: dict = {"defaults": {"index": {"max_terms_count": "65536"}}}
        spec = self.mappings[index].get("properties", {}).get("full_doc_id")
        if spec is not None:
            entry["mappings"] = {"properties": {"full_doc_id": spec}}
        if index in self.max_terms:
            entry["settings"] = {"index": {"max_terms_count": self.max_terms[index]}}
        return {index: entry}

    async def put_mapping(self, index, body):
        if "properties" in body and self.put_properties_error is not None:
            raise self.put_properties_error
        mappings = self.mappings[index]
        if "_meta" in body:
            mappings["_meta"] = body["_meta"]
        if "properties" in body:
            mappings.setdefault("properties", {}).update(body["properties"])

    async def delete(self, index, **kwargs):
        self.mappings.pop(index, None)

    async def refresh(self, index=None, **kwargs):
        return None

    def client(self):
        from opensearchpy import AsyncOpenSearch

        client = AsyncMock(spec=AsyncOpenSearch)
        client.indices = AsyncMock()
        client.indices.exists = AsyncMock(side_effect=self.exists)
        client.indices.create = AsyncMock(side_effect=self.create)
        client.indices.get_mapping = AsyncMock(side_effect=self.get_mapping)
        client.indices.get = AsyncMock(side_effect=self.get)
        client.indices.put_mapping = AsyncMock(side_effect=self.put_mapping)
        client.indices.delete = AsyncMock(side_effect=self.delete)
        client.indices.refresh = AsyncMock(side_effect=self.refresh)
        client.count = AsyncMock(return_value={"count": 0})
        client.search = AsyncMock(
            return_value={"hits": {"hits": [], "total": {"value": 0}}}
        )
        client.mget = AsyncMock(return_value={"docs": []})
        return client

    # -- helpers used by the tests ------------------------------------------

    def meta_of(self, index):
        return self.mappings[index].get("_meta", {})

    def seed_index(self, index, *, model, dim, workspace="ws", namespace="entities"):
        """Place an index built by another process/configuration."""
        meta = {
            _WORKSPACE_META_KEY: workspace,
            _FINAL_NAMESPACE_META_KEY: f"{workspace}_{namespace}",
        }
        if model is not None:
            meta[VECTOR_SPACE_MODEL_KEY] = model
        if dim is not None:
            meta[VECTOR_SPACE_DIM_KEY] = dim
        self.mappings[index] = {
            "properties": {"vector": {"type": "knn_vector", "dimension": dim}},
            "_meta": meta,
        }


class _Embed:
    max_token_size = 100

    def __init__(self, model_name="model-a", embedding_dim=8):
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.calls = 0

    async def __call__(self, texts, **kwargs):
        self.calls += 1
        return np.zeros((len(texts), self.embedding_dim), dtype=np.float32)


@pytest.fixture
def cluster():
    return FakeCluster()


@pytest.fixture
def global_config():
    return {
        "embedding_batch_num": 10,
        "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
    }


def _storage(
    global_config, embed, workspace="ws", namespace="entities", meta_fields=None
):
    return OpenSearchVectorDBStorage(
        namespace=namespace,
        global_config=global_config,
        embedding_func=embed,
        workspace=workspace,
        meta_fields=meta_fields,
    )


async def _initialize(storage, cluster):
    with patch.object(ClientManager, "get_client", return_value=cluster.client()):
        await storage.initialize()
    return storage


INDEX = "ws_entities"


# ---------------------------------------------------------------------------
# The marker is recorded
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_created_index_records_its_embedding_space(global_config, cluster):
    await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)

    meta = cluster.meta_of(INDEX)
    assert meta[VECTOR_SPACE_MODEL_KEY] == "bge-m3"
    assert meta[VECTOR_SPACE_DIM_KEY] == 8
    # The ownership identity the marker rides alongside must survive.
    assert meta[_WORKSPACE_META_KEY] == "ws"
    assert meta[_FINAL_NAMESPACE_META_KEY] == "ws_entities"
    # Only the chunk index maps full_doc_id (see the doc_ids section).
    assert "full_doc_id" not in cluster.mappings[INDEX]["properties"]


@pytest.mark.asyncio
async def test_an_unknown_model_records_no_model_key(global_config, cluster):
    # A recorded None would be indistinguishable from "written before the
    # marker existed", making the never-refuse rule permanent for this index.
    await _initialize(_storage(global_config, _Embed(None, 8)), cluster)

    meta = cluster.meta_of(INDEX)
    assert VECTOR_SPACE_MODEL_KEY not in meta
    assert meta[VECTOR_SPACE_DIM_KEY] == 8


# ---------------------------------------------------------------------------
# Attach path 1: the index already exists
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_attaching_refuses_an_index_built_by_another_model(
    global_config, cluster
):
    """The defect: same dimension, different model, nothing notices."""
    cluster.seed_index(INDEX, model="bge-m3", dim=8)

    with pytest.raises(VectorSpaceMismatchError) as excinfo:
        await _initialize(_storage(global_config, _Embed("e5-large", 8)), cluster)

    message = str(excinfo.value)
    assert "'bge-m3' -> 'e5-large'" in message
    assert "lightrag-rebuild-vdb" in message
    # Never a raw repair command: put_mapping replaces _meta wholesale, so a
    # hand-run PUT carrying only the new keys would strip the ownership
    # identity and hand the index to a folding-equivalent deployment.
    assert "_mapping" not in message


@pytest.mark.asyncio
async def test_attaching_accepts_the_same_model(global_config, cluster):
    cluster.seed_index(INDEX, model="bge-m3", dim=8)
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)
    assert storage._index_ready is True


@pytest.mark.asyncio
async def test_an_index_predating_the_marker_is_still_servable(global_config, cluster):
    """Absent evidence never refuses, or every pre-upgrade index is refused."""
    cluster.seed_index(INDEX, model=None, dim=8)
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)
    assert storage._index_ready is True


@pytest.mark.asyncio
async def test_attaching_is_not_a_backfill(global_config, cluster):
    """An unmarked index is served, NOT stamped with this process's model.

    Blind adoption would record the new model's name over the old model's
    vectors for an operator who upgrades and swaps models in one step — a lie
    recorded permanently, after which the gate can never fire. Backfill needs
    evidence that the vectors really came from this model, and that evidence is
    gathered one layer up.
    """
    cluster.seed_index(INDEX, model=None, dim=8)
    await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)
    assert VECTOR_SPACE_MODEL_KEY not in cluster.meta_of(INDEX)


@pytest.mark.asyncio
async def test_attaching_refuses_a_foreign_dimension(global_config, cluster):
    cluster.seed_index(INDEX, model="bge-m3", dim=16)

    with pytest.raises(VectorSpaceMismatchError, match="16 -> 8"):
        await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)


# ---------------------------------------------------------------------------
# Attach path 2: losing the indices.create race
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_losing_the_create_race_still_validates_compatibility(
    global_config, cluster
):
    """The bug this closes, independent of any model swap.

    Two workers start together; the loser of indices.create attaches to an
    index it did not build and, on main, validated OWNERSHIP only. A workspace
    that folds onto the same index could then mark itself ready against vectors
    of another dimension entirely.
    """
    storage = _storage(global_config, _Embed("e5-large", 8))
    client = cluster.client()

    async def _exists_then_lose(index):
        # exists() says no, and a peer creates the index before our create().
        cluster.seed_index(index, model="bge-m3", dim=8)
        return False

    client.indices.exists = AsyncMock(side_effect=_exists_then_lose)

    with patch.object(ClientManager, "get_client", return_value=client):
        with pytest.raises(VectorSpaceMismatchError, match="'bge-m3' -> 'e5-large'"):
            await storage.initialize()

    assert storage._index_ready is False


@pytest.mark.asyncio
async def test_losing_the_create_race_accepts_a_compatible_index(
    global_config, cluster
):
    storage = _storage(global_config, _Embed("bge-m3", 8))
    client = cluster.client()

    async def _exists_then_lose(index):
        cluster.seed_index(index, model="bge-m3", dim=8)
        return False

    client.indices.exists = AsyncMock(side_effect=_exists_then_lose)

    with patch.object(ClientManager, "get_client", return_value=client):
        await storage.initialize()

    assert storage._index_ready is True


@pytest.mark.asyncio
async def test_an_unreadable_mapping_after_the_create_race_fails_closed(
    global_config, cluster
):
    """ "I could not look" is not evidence that the index is usable.

    A mapping that PARSES but records nothing is absent evidence and is served
    (see above). A get_mapping that FAILS is a different thing entirely, and it
    must propagate rather than let this instance mark itself ready one line
    later.
    """
    storage = _storage(global_config, _Embed("bge-m3", 8))
    client = cluster.client()
    calls = {"n": 0}

    async def _exists_then_lose(index):
        cluster.seed_index(index, model="bge-m3", dim=8)
        return False

    async def _get_mapping(index):
        calls["n"] += 1
        # The claim check reads first; fail the compatibility read after it.
        if calls["n"] <= 1:
            return {index: {"mappings": cluster.mappings[index]}}
        raise ConnectionError("cluster unreachable")

    client.indices.exists = AsyncMock(side_effect=_exists_then_lose)
    client.indices.get_mapping = AsyncMock(side_effect=_get_mapping)

    with patch.object(ClientManager, "get_client", return_value=client):
        with pytest.raises(ConnectionError):
            await storage.initialize()

    assert storage._index_ready is False


# ---------------------------------------------------------------------------
# Attach path 3: the read-path readiness probe
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_presence_recheck_refuses_a_foreign_model(global_config, cluster):
    """A peer can rebuild the index under another model while we are marked.

    The probe is the only thing standing between that and a read path serving
    another embedding space's neighbours as ours.
    """
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)
    storage._mark_index_missing()
    # The index came back — rebuilt by a different embedding configuration.
    cluster.seed_index(INDEX, model="e5-large", dim=8)

    with pytest.raises(VectorSpaceMismatchError, match="'e5-large' -> 'bge-m3'"):
        await storage.query("anything", top_k=5)

    assert storage._index_ready is False


@pytest.mark.asyncio
async def test_presence_recheck_accepts_the_same_model(global_config, cluster):
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)
    storage._mark_index_missing()

    assert await storage.query("anything", top_k=5) == []
    assert storage._index_ready is True


# ---------------------------------------------------------------------------
# A refusal must stay recoverable
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_refused_instance_can_still_drop(global_config, cluster):
    """The wedge this removes.

    initialize() used to assign _flush_lock AFTER the compatibility gate, so a
    refused instance carried None and drop() died on ``async with None``. The
    operator then had to delete the index through the OpenSearch API by hand —
    exactly the out-of-band step lightrag-rebuild-vdb exists to avoid.
    """
    cluster.seed_index(INDEX, model="bge-m3", dim=8)
    storage = _storage(global_config, _Embed("e5-large", 8))

    with patch.object(ClientManager, "get_client", return_value=cluster.client()):
        with pytest.raises(VectorSpaceMismatchError):
            await storage.initialize()

        assert storage._flush_lock is not None
        assert storage.client is not None

        result = await storage.drop()

    assert result["status"] == "success"


@pytest.mark.asyncio
async def test_drop_reprovisions_the_index_in_the_current_space(global_config, cluster):
    """drop() + initialize() is the tool's whole recovery; it must converge."""
    cluster.seed_index(INDEX, model="bge-m3", dim=8)
    storage = _storage(global_config, _Embed("e5-large", 16))
    client = cluster.client()

    with patch.object(ClientManager, "get_client", return_value=client):
        with pytest.raises(VectorSpaceMismatchError):
            await storage.initialize()

        assert (await storage.drop())["status"] == "success"

        meta = cluster.meta_of(INDEX)
        assert meta[VECTOR_SPACE_MODEL_KEY] == "e5-large"
        assert meta[VECTOR_SPACE_DIM_KEY] == 16
        assert cluster.mappings[INDEX]["properties"]["vector"]["dimension"] == 16

        # The second attach is the ordinary path and no longer refuses.
        await storage.initialize()

    assert storage._index_ready is True


# ---------------------------------------------------------------------------
# Adoption: the evidence-carrying backfill the attach path refuses to do
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unmarked_index_reports_adoption_pending(global_config, cluster):
    """The state ``test_attaching_is_not_a_backfill`` leaves behind. Someone
    has to end that silence, and it is the probe one layer up."""
    cluster.seed_index(INDEX, model=None, dim=8)
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)

    assert await storage.vector_space_adoption_pending() is True


@pytest.mark.asyncio
async def test_a_marked_index_reports_nothing_pending(global_config, cluster):
    cluster.seed_index(INDEX, model="bge-m3", dim=8)
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)

    assert await storage.vector_space_adoption_pending() is False


@pytest.mark.asyncio
async def test_an_index_this_process_created_reports_nothing_pending(
    global_config, cluster
):
    """Its marker went in with the create body, so there is nothing to adopt
    and no mapping read to pay for."""
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)

    assert await storage.vector_space_adoption_pending() is False


@pytest.mark.asyncio
async def test_a_process_with_no_model_has_nothing_to_adopt(global_config, cluster):
    cluster.seed_index(INDEX, model=None, dim=8)
    storage = await _initialize(_storage(global_config, _Embed(None, 8)), cluster)

    assert await storage.vector_space_adoption_pending() is False


@pytest.mark.asyncio
async def test_adoption_records_the_marker_and_ends_the_silence(global_config, cluster):
    cluster.seed_index(INDEX, model=None, dim=8)
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)

    assert await storage.adopt_vector_space() is True
    assert cluster.meta_of(INDEX)[VECTOR_SPACE_MODEL_KEY] == "bge-m3"
    assert await storage.vector_space_adoption_pending() is False

    peer = _storage(global_config, _Embed("e5-large", 8))
    with pytest.raises(VectorSpaceMismatchError):
        await _initialize(peer, cluster)


@pytest.mark.asyncio
async def test_adoption_keeps_the_workspace_identity(global_config, cluster):
    """``put_mapping`` replaces ``_meta`` wholesale. Dropping the existing keys
    would strip the workspace ownership marker and hand the index to any
    folding-equivalent deployment."""
    cluster.seed_index(INDEX, model=None, dim=8)
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)

    await storage.adopt_vector_space()

    meta = cluster.meta_of(INDEX)
    assert meta[_WORKSPACE_META_KEY] == "ws"
    assert meta[_FINAL_NAMESPACE_META_KEY] == "ws_entities"


@pytest.mark.asyncio
async def test_a_denied_mapping_write_reports_failure_instead_of_raising(
    global_config, cluster
):
    """Adoption must never take the process down: a read-only account, a
    restored snapshot or ``index.blocks.write`` leaves the index unmarked,
    which is where every index was before this feature existed."""
    cluster.seed_index(INDEX, model=None, dim=8)
    storage = await _initialize(_storage(global_config, _Embed("bge-m3", 8)), cluster)
    storage.client.indices.put_mapping = AsyncMock(
        side_effect=RuntimeError("cluster_block_exception")
    )

    assert await storage.adopt_vector_space() is False
    assert VECTOR_SPACE_MODEL_KEY not in cluster.meta_of(INDEX)


# ---------------------------------------------------------------------------
# doc_ids: the full_doc_id keyword mapping and the cached filter path
# ---------------------------------------------------------------------------

CHUNKS = "ws_chunks"
_KEYWORD = {"type": "keyword"}
# What dynamic mapping gives an index created before the keyword mapping.
_DYNAMIC = {
    "type": "text",
    "fields": {"keyword": {"type": "keyword", "ignore_above": 256}},
}


def _chunk_storage(global_config):
    return _storage(
        global_config,
        _Embed("bge-m3", 8),
        namespace="chunks",
        meta_fields={"full_doc_id", "content"},
    )


def _seed_chunks(cluster, spec):
    cluster.seed_index(CHUNKS, model="bge-m3", dim=8, namespace="chunks")
    if spec is not None:
        cluster.mappings[CHUNKS]["properties"]["full_doc_id"] = spec


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seeded, mapped",
    [
        pytest.param("none", _KEYWORD, id="created"),
        # The content_hash pattern: a field nothing mapped yet is added.
        pytest.param(None, _KEYWORD, id="added-to-an-old-index"),
        # A mapped field cannot be changed; the query uses its .keyword path.
        pytest.param(_DYNAMIC, _DYNAMIC, id="dynamic-left-alone"),
        # A denied mapping write is logged, not raised: the storage still
        # starts, and a filtered query refuses while the field is unmapped.
        pytest.param("denied", None, id="put-denied"),
    ],
)
async def test_a_chunk_index_maps_full_doc_id_as_keyword(
    global_config, cluster, seeded, mapped
):
    if seeded == "denied":
        _seed_chunks(cluster, None)
        cluster.put_properties_error = RequestError(403, "denied", {})
    elif seeded != "none":
        _seed_chunks(cluster, seeded)

    storage = await _initialize(_chunk_storage(global_config), cluster)

    assert cluster.mappings[CHUNKS]["properties"].get("full_doc_id") == mapped
    assert storage._index_ready is True


@pytest.mark.asyncio
async def test_losing_the_create_race_also_backfills_full_doc_id(
    global_config, cluster
):
    """The same gap as ``test_losing_the_create_race_accepts_a_compatible_index``,
    for the doc_ids mapping instead of the embedding-space marker.

    A rolling deploy can pit an old-version winner of ``indices.create``
    (whose body never mapped ``full_doc_id``) against a new-version loser
    attaching here. Both attach paths ("the index already exists" and "we
    lost the create race") call ``_assert_index_is_usable`` for the same
    reason; before this fix only the first one also called
    ``_ensure_doc_filter_mapping``, so the loser's own doc_ids support never
    took effect on this index until an unrelated restart happened to take the
    other branch.
    """
    storage = _chunk_storage(global_config)
    client = cluster.client()

    async def _exists_then_lose(index):
        # A peer (old version: no full_doc_id in its create body) wins the race.
        cluster.seed_index(index, model="bge-m3", dim=8, namespace="chunks")
        return False

    client.indices.exists = AsyncMock(side_effect=_exists_then_lose)

    with patch.object(ClientManager, "get_client", return_value=client):
        await storage.initialize()

    assert storage._index_ready is True
    assert cluster.mappings[CHUNKS]["properties"].get("full_doc_id") == _KEYWORD


_HIT = {
    "hits": {
        "hits": [{"_id": "c1", "_score": 1.0, "_source": {"full_doc_id": "a"}}],
        "total": {"value": 1},
    }
}
_NO_HIT = {"hits": {"hits": [], "total": {"value": 0}}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "before, after, outcome",
    [
        # Found something: the cached path is used, nothing is re-read.
        pytest.param(_KEYWORD, "same", "cached", id="cached"),
        # Found nothing on an unchanged mapping: one re-read, no second search.
        pytest.param(_KEYWORD, "same", ["full_doc_id"], id="empty-same-path"),
        # A peer's drop() recreated the index with keyword: the cached
        # .keyword matched nothing, so the search runs again on the new path.
        pytest.param(
            _DYNAMIC, _KEYWORD, ["full_doc_id.keyword", "full_doc_id"], id="path-moved"
        ),
        # terms on a text field matches nothing, silently: refused instead,
        # pointing at a rebuild (only a new index can change the type).
        pytest.param(
            _KEYWORD, {"type": "text"}, "lightrag-rebuild-vdb", id="text-only"
        ),
        # Never added (a denied mapping write): a restart retries it, so no
        # destructive rebuild is suggested.
        pytest.param(_KEYWORD, None, "restart the server", id="unmapped"),
        # The index went missing: a confirmed absence, not an error.
        pytest.param(_KEYWORD, "deleted", [], id="index-deleted"),
        # A cached limit that would refuse is read again first ...
        pytest.param(_KEYWORD, "limit-raised", "accepted", id="limit-raised"),
        # ... and one lowered since makes OpenSearch fail the search, which
        # ends in the refusal, not that transport error.
        pytest.param(_KEYWORD, "limit-lowered", "max_terms_count", id="limit-lowered"),
    ],
)
async def test_the_cached_filter_path_is_reread_when_it_could_be_stale(
    global_config, cluster, before, after, outcome
):
    """The mapping is read once and cached; a stale cache can only find
    nothing (or refuse), so those two outcomes re-read it before answering."""
    storage = await _initialize(_chunk_storage(global_config), cluster)
    props = cluster.mappings[CHUNKS]["properties"]
    props["full_doc_id"] = before
    if after == "limit-raised":
        cluster.max_terms[CHUNKS] = "1"
    storage.client.search.return_value = _HIT
    await storage.query("q", top_k=3, query_embedding=[0.1] * 8, doc_ids=["a"])
    reads = cluster.mapping_reads
    assert reads == 1

    # What a peer's drop(), or an operator, changes meanwhile.
    if after == "deleted":
        del cluster.mappings[CHUNKS]
    elif after == "limit-raised":
        cluster.max_terms[CHUNKS] = "2"
    elif after == "limit-lowered":
        cluster.max_terms[CHUNKS] = "1"
    elif after is None:
        props.pop("full_doc_id")
    elif after != "same":
        props["full_doc_id"] = after
    storage.client.search.reset_mock()
    storage.client.search.return_value = (
        _HIT if outcome in ("cached", "accepted") else _NO_HIT
    )
    if after == "limit-lowered":
        # OpenSearch's own response for it (opensearch-py puts the root
        # cause's reason into the exception's text).
        reason = (
            "failed to create query: The number of terms [2] used in the Terms "
            "Query request has exceeded the allowed maximum of [1]. This maximum "
            "can be set by changing the [index.max_terms_count] index level setting."
        )
        storage.client.search.side_effect = RequestError(
            400,
            "search_phase_execution_exception",
            {"error": {"root_cause": [{"reason": reason}], "reason": reason}},
        )

    call = storage.query("q", top_k=3, query_embedding=[0.1] * 8, doc_ids=["b", "a"])
    if outcome == []:
        assert await call == []
        assert storage._index_ready is False
        return
    if isinstance(outcome, str) and outcome not in ("cached", "accepted"):
        with pytest.raises(QueryDocFilterError, match=outcome) as refused:
            await call
        assert ("lightrag-rebuild-vdb" in str(refused.value)) is isinstance(after, dict)
        assert cluster.mapping_reads == reads + 1
        return
    await call
    paths = [
        next(iter(c.kwargs["body"]["query"]["knn"]["vector"]["filter"]["terms"]))
        for c in storage.client.search.call_args_list
    ]
    if outcome == "cached":
        assert (paths, cluster.mapping_reads) == (["full_doc_id"], reads)
    elif outcome == "accepted":
        assert (paths, cluster.mapping_reads) == (["full_doc_id"], reads + 1)
    else:
        assert (paths, cluster.mapping_reads) == (outcome, reads + 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spec, max_terms, doc_ids, refusal",
    [
        pytest.param(_KEYWORD, "2", ["a", "b"], None, id="at-max-terms"),
        pytest.param(_KEYWORD, "2", ["a", "b", "c"], "max_terms_count", id="over"),
        pytest.param(_DYNAMIC, None, ["x" * 256], None, id="at-ignore-above"),
        # ignore_above counts UTF-16 units: 129 emoji are 258 of them.
        pytest.param(_DYNAMIC, None, ["\U0001f600" * 129], "ignore_above", id="utf16"),
        pytest.param(_KEYWORD, None, ["x" * 300], None, id="keyword-no-limit"),
        pytest.param(_KEYWORD, None, [], "empty", id="empty-sends-nothing"),
    ],
)
async def test_selections_the_index_cannot_filter_are_refused(
    global_config, cluster, spec, max_terms, doc_ids, refusal
):
    _seed_chunks(cluster, spec)
    if max_terms is not None:
        cluster.max_terms[CHUNKS] = max_terms
    storage = await _initialize(_chunk_storage(global_config), cluster)

    # No precomputed vector: a refusal must come before the embedding call.
    call = storage.query("q", top_k=3, doc_ids=doc_ids)
    if refusal == "empty":
        assert await call == []
        storage.client.indices.get.assert_not_called()
    elif refusal is not None:
        with pytest.raises(QueryDocFilterError, match=refusal):
            await call
    else:
        await call
    assert storage.client.search.called is (refusal is None)
    assert storage.embedding_func.calls == (1 if refusal is None else 0)
