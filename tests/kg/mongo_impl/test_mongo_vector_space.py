"""Embedding-space provenance on the MongoDB vector collection.

The collection name on this backend carries no model information, so an
operator who swaps to a *different model of the same dimension* keeps querying
the previous model's vectors out of the very same collection. The fix is a
marker in the collection's JSON Schema validator ``description`` — metadata, so
no ``$vectorSearch`` and no ``_id`` / ``src_id`` / ``tgt_id`` find can reach it,
and no future full-collection scan owes it an exclusion.

The half that needed the most care is ``drop()``. ``delete_many({})`` removes
documents, not the Atlas search index and not the validator, so a drop that
went straight to ``create_vector_index_if_not_exists()`` re-read the surviving
index definition and raised the same mismatch again — and ``except
PyMongoError`` did not catch that raise. The condition was unrecoverable even
once ``lightrag-rebuild-vdb`` managed to call ``drop()``. The tests below pin
convergence: drop, then attach, and the second attach must not refuse.

Rules pinned here (see ``docs/design/VectorSpaceProvenance.md``):

- a collection created by this backend records the model and dimension;
- attach refuses a foreign model or dimension, with a TYPED exception;
- absent evidence never refuses, and attach is not a backfill;
- a refused instance stays drop-capable, and drop converges;
- a ``collMod`` that is denied degrades to unmarked, never to a refusal.

The doc_ids section pins ``full_doc_id`` as a filter field of the chunk index;
tests/tools/test_migrate_mongo_doc_filter.py drives this fake for the
migration tool.

The Mongo fake is stateful: the collection, its validator and its search index
outlive a storage instance, which is the only way to express "a previous
deployment left this behind".
"""

import asyncio
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest

pytest.importorskip(
    "pymongo",
    reason="pymongo is required for Mongo storage tests",
)

from pymongo.errors import OperationFailure  # type: ignore  # noqa: E402

from lightrag.exceptions import (  # noqa: E402
    QueryDocFilterError,
    VectorSpaceMismatchError,
)
from lightrag.kg.mongo_impl import (  # noqa: E402
    ClientManager,
    MongoVectorDBStorage,
    _read_validator_vector_space,
)

pytestmark = pytest.mark.offline

COLLECTION = "test_entities"
INDEX = "vector_knn_index_test_entities"


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


@asynccontextmanager
async def _mock_lock():
    yield


def _mock_lock_factory(*args, **kwargs):
    return _mock_lock()


@pytest.fixture(autouse=True)
def patch_locks(monkeypatch):
    monkeypatch.delenv("MONGODB_WORKSPACE", raising=False)
    cache: dict[tuple, asyncio.Lock] = {}

    def namespace_lock(namespace, workspace=None, enable_logging=False):
        return cache.setdefault((namespace, workspace or ""), asyncio.Lock())

    with (
        patch(
            "lightrag.kg.mongo_impl.get_data_init_lock",
            side_effect=_mock_lock_factory,
        ),
        patch("lightrag.kg.mongo_impl.get_namespace_lock", side_effect=namespace_lock),
    ):
        yield


class _AsyncCursor:
    def __init__(self, docs):
        self._docs = list(docs)

    async def to_list(self, length=None):
        return list(self._docs)


class FakeMongo:
    """One stateful MongoDB: collections, validators and search indexes."""

    def __init__(self):
        self.collections: dict[str, dict] = {}
        self.search_indexes: dict[str, dict] = {}
        self.collmod_error: Exception | None = None
        self.collmod_calls: list[dict] = []
        self.dropped_indexes: list[str] = []
        # Search index updates: None succeeds; an exception is raised instead.
        self.update_error: Exception | None = None
        # With update_lands, the update is applied before the error is raised
        # (a reply lost after the server acted).
        self.update_lands = False
        # False: an accepted update is not reflected yet (status and version
        # as before), as a listing taken right after the request can be.
        self.update_bumps_version = True
        # A dropped index that stays listed (DELETING).
        self.drop_lingers = False
        # The next $vectorSearch raises this.
        self.aggregate_error: Exception | None = None
        # create_search_index raises this; with create_raced, after another
        # process (a restarting server) created the index first.
        self.create_error: Exception | None = None
        self.create_raced = False
        self.updated_indexes: list[str] = []
        self.created_indexes: list[str] = []
        # The status a created or updated index reports (Atlas builds it).
        self.build_status = "READY"
        # A created index stays PENDING and not queryable for this many
        # listings before it reaches build_status (0: built at once).
        self.build_listings = 0
        # The index is gone from this listing on (dropped by someone else).
        self.vanish_at_listing: int | None = None
        self._listings = 0
        # A polling loop that never ends fails here at once, instead of
        # spinning until its timeout while every call is recorded.
        self.max_listings = 50
        self._building: dict[str, int] = {}
        self.pipelines: list[list] = []

    # -- seeding ------------------------------------------------------------

    def seed_collection(
        self,
        name=COLLECTION,
        *,
        validator=None,
        index_dim=None,
        index=INDEX,
        doc_filter=False,
        status="READY",
        served_doc_filter=None,
        queryable=True,
        version=0,
    ):
        """Leave behind what a previous deployment would have left."""
        self.collections[name] = {"validator": validator}
        if index_dim is not None:
            fields = [
                {
                    "type": "vector",
                    "path": "vector",
                    "numDimensions": index_dim,
                    "similarity": "cosine",
                }
            ]
            if doc_filter:
                fields.append({"type": "filter", "path": "full_doc_id"})
            self.search_indexes[index] = {
                "name": index,
                "status": status,
                "queryable": queryable,
                "latestDefinition": {"fields": fields},
            }
            if version is not None:
                # Atlas Local reports no definition version at all.
                self.search_indexes[index]["latestDefinitionVersion"] = {
                    "version": version
                }
            if isinstance(served_doc_filter, list):
                # Several hosts, each serving its own definition.
                self.search_indexes[index]["statusDetail"] = [
                    {
                        "hostname": f"h{n}",
                        "mainIndex": {
                            "definition": {
                                "fields": fields[:1] + (fields[1:] if serves else [])
                            }
                        },
                    }
                    for n, serves in enumerate(served_doc_filter)
                ]
            elif served_doc_filter == "unreported":
                # A host listed without the definition it serves.
                self.search_indexes[index]["statusDetail"] = [{"hostname": "h0"}]
            elif served_doc_filter is not None:
                # What the host serves (mainIndex), as Atlas reports it.
                served = fields[:1] + (fields[1:] if served_doc_filter else [])
                self.search_indexes[index]["statusDetail"] = [
                    {"hostname": "h0", "mainIndex": {"definition": {"fields": served}}}
                ]

    def validator_of(self, name=COLLECTION):
        return self.collections[name]["validator"]

    def index_dim(self):
        index = self.search_indexes.get(INDEX)
        if index is None:
            return None
        return index["latestDefinition"]["fields"][0]["numDimensions"]

    # -- database -----------------------------------------------------------

    async def list_collection_names(self):
        return list(self.collections)

    async def create_collection(self, name, **kwargs):
        self.collections[name] = {"validator": kwargs.get("validator")}
        return self._collection()

    def get_collection(self, name):
        return self._collection()

    async def list_collections(self, filter=None):
        name = (filter or {}).get("name")
        rows = [
            {
                "name": n,
                "options": {"validator": c["validator"]} if c["validator"] else {},
            }
            for n, c in self.collections.items()
            if name is None or n == name
        ]
        return _AsyncCursor(rows)

    async def command(self, command, name=None, **kwargs):
        assert command == "collMod"
        self.collmod_calls.append(kwargs)
        if self.collmod_error is not None:
            raise self.collmod_error
        self.collections[name]["validator"] = kwargs.get("validator")

    # -- collection ---------------------------------------------------------

    async def list_search_indexes(self, name=None):
        self._listings += 1
        if self._listings > self.max_listings:
            raise AssertionError(f"more than {self.max_listings} index listings")
        if self._listings == self.vanish_at_listing:
            self.search_indexes.clear()
        for index_name, left in list(self._building.items()):
            if left:
                self._building[index_name] = left - 1
            elif index_name in self.search_indexes:
                del self._building[index_name]
                self.search_indexes[index_name].update(
                    status=self.build_status,
                    queryable=self.build_status == "READY",
                )
        return _AsyncCursor(
            [i for n, i in self.search_indexes.items() if name in (None, n)]
        )

    async def create_search_index(self, model):
        document = model.document
        if self.create_error is not None and not self.create_raced:
            raise self.create_error
        self.created_indexes.append(document["name"])
        building = self.build_listings > 0
        self.search_indexes[document["name"]] = {
            "name": document["name"],
            "status": "PENDING" if building else self.build_status,
            "queryable": False if building else self.build_status == "READY",
            "latestDefinition": document["definition"],
        }
        if building:
            self._building[document["name"]] = self.build_listings
        if self.create_error is not None:
            raise self.create_error

    async def update_search_index(self, name, definition):
        if self.update_error is not None and not self.update_lands:
            raise self.update_error
        self.updated_indexes.append(name)
        index = self.search_indexes[name]
        if not self.update_bumps_version:
            # Atlas still lists the state from before the update.
            index["latestDefinition"] = definition
        else:
            # Atlas keeps serving the old version while the new one builds.
            index.update(status=self.build_status, latestDefinition=definition)
            if "latestDefinitionVersion" in index:
                index["latestDefinitionVersion"] = {
                    "version": index["latestDefinitionVersion"]["version"] + 1
                }
        if self.update_error is not None:
            raise self.update_error

    async def drop_search_index(self, name):
        self.dropped_indexes.append(name)
        if not self.drop_lingers:
            self.search_indexes.pop(name, None)

    async def aggregate(self, pipeline, **kwargs):
        """$vectorSearch, refusing a filter the SERVED definition lacks, as
        Atlas does ("Path 'full_doc_id' needs to be indexed as filter"). The
        submitted definition is served only once the index is READY."""
        self.pipelines.append(pipeline)
        if self.aggregate_error is not None:
            raise self.aggregate_error
        stage = pipeline[0]["$vectorSearch"]
        index = self.search_indexes[stage["index"]]
        if "filter" in stage and not (
            index["status"] == "READY"
            and any(
                f.get("type") == "filter" and f.get("path") == "full_doc_id"
                for f in index["latestDefinition"]["fields"]
            )
        ):
            raise OperationFailure("Path 'full_doc_id' needs to be indexed as filter")
        return _AsyncCursor([])

    def db(self):
        db = MagicMock()
        db.list_collection_names = AsyncMock(side_effect=self.list_collection_names)
        db.create_collection = AsyncMock(side_effect=self.create_collection)
        db.get_collection = MagicMock(side_effect=self.get_collection)
        db.list_collections = AsyncMock(side_effect=self.list_collections)
        db.command = AsyncMock(side_effect=self.command)
        return db

    def _collection(self):
        collection = MagicMock()
        collection.list_search_indexes = AsyncMock(side_effect=self.list_search_indexes)
        collection.create_search_index = AsyncMock(side_effect=self.create_search_index)
        collection.drop_search_index = AsyncMock(side_effect=self.drop_search_index)
        collection.update_search_index = AsyncMock(side_effect=self.update_search_index)
        collection.aggregate = AsyncMock(side_effect=self.aggregate)
        collection.delete_many = AsyncMock(return_value=MagicMock(deleted_count=3))
        collection.bulk_write = AsyncMock()
        collection.find = MagicMock(return_value=_AsyncCursor([]))
        collection.find_one = AsyncMock(return_value=None)
        return collection


class _Embed:
    max_token_size = 512

    def __init__(self, model_name="model-a", embedding_dim=8):
        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.calls = 0

    async def __call__(self, texts, **kwargs):
        self.calls += 1
        return np.zeros((len(texts), self.embedding_dim), dtype=np.float32)


CHUNKS = "test_chunks"
CHUNKS_INDEX = "vector_knn_index_test_chunks"
_FILTER_FIELD = {"type": "filter", "path": "full_doc_id"}


@pytest.fixture
def mongo():
    return FakeMongo()


def _storage(embed, workspace="test", namespace="entities", meta_fields=None):
    return MongoVectorDBStorage(
        namespace=namespace,
        workspace=workspace,
        global_config={
            "embedding_batch_num": 10,
            "vector_db_storage_cls_kwargs": {"cosine_better_than_threshold": 0.2},
        },
        embedding_func=embed,
        meta_fields=meta_fields or {"content"},
    )


async def _initialize(storage, mongo):
    with patch.object(ClientManager, "get_client", return_value=mongo.db()):
        await storage.initialize()
    return storage


def _marker(mongo):
    return _read_validator_vector_space(mongo.validator_of())


# ---------------------------------------------------------------------------
# The marker is recorded
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_created_collection_records_its_embedding_space(mongo):
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)
    assert _marker(mongo) == ("bge-m3", 8)
    # Only the chunk index declares a filter field (see the doc_ids section).
    fields = mongo.search_indexes[INDEX]["latestDefinition"]["fields"]
    assert [f["type"] for f in fields] == ["vector"]


@pytest.mark.asyncio
async def test_an_unknown_model_records_no_model(mongo):
    # A recorded None would be indistinguishable from "written before the
    # marker existed", making the never-refuse rule permanent for it.
    await _initialize(_storage(_Embed(None, 8)), mongo)
    assert _marker(mongo) == (None, 8)


@pytest.mark.asyncio
async def test_the_marker_is_not_a_document(mongo):
    """It must never become a row: a row in the ANN index can be recalled."""
    storage = await _initialize(_storage(_Embed("bge-m3", 8)), mongo)
    storage._data.bulk_write.assert_not_called()
    assert "description" in mongo.validator_of()["$jsonSchema"]


# ---------------------------------------------------------------------------
# Attach
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_attaching_refuses_a_collection_built_by_another_model(mongo):
    """The defect: same dimension, different model, same collection."""
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)

    with pytest.raises(VectorSpaceMismatchError) as excinfo:
        await _initialize(_storage(_Embed("e5-large", 8)), mongo)

    message = str(excinfo.value)
    assert "'bge-m3' -> 'e5-large'" in message
    assert "lightrag-rebuild-vdb" in message


@pytest.mark.asyncio
async def test_attaching_accepts_the_same_model(mongo):
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)
    assert _marker(mongo) == ("bge-m3", 8)


@pytest.mark.asyncio
async def test_attaching_refuses_a_foreign_dimension(mongo):
    """The index definition is the physical truth, and it outranks the marker."""
    mongo.seed_collection(validator=None, index_dim=16)

    with pytest.raises(VectorSpaceMismatchError, match="16 -> 8"):
        await _initialize(_storage(_Embed("bge-m3", 8)), mongo)


@pytest.mark.asyncio
async def test_a_collection_predating_the_marker_is_still_servable(mongo):
    """Absent evidence never refuses, or every pre-upgrade collection is."""
    mongo.seed_collection(validator=None, index_dim=8)
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)


@pytest.mark.asyncio
async def test_a_foreign_validator_reads_as_absent_rather_than_refusing(mongo):
    """Someone else's validator is not our marker, and not a mismatch."""
    mongo.seed_collection(
        validator={"$jsonSchema": {"bsonType": "object", "description": "ops notes"}},
        index_dim=8,
    )
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)


@pytest.mark.asyncio
async def test_attaching_is_not_a_backfill(mongo):
    """An unmarked collection is served, NOT stamped with this model.

    Blind adoption would record the new model's name over the old model's
    vectors for an operator who upgrades and swaps models in one step — a lie
    recorded permanently, after which the gate can never fire. Backfill needs
    evidence, gathered one layer up.
    """
    mongo.seed_collection(validator=None, index_dim=8)
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)

    assert mongo.validator_of() is None
    assert mongo.collmod_calls == []


# ---------------------------------------------------------------------------
# A refusal must stay recoverable — the part that was unrecoverable
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_refused_instance_can_still_drop(mongo):
    """initialize() used to take the flush lock AFTER the gate."""
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)
    storage = _storage(_Embed("e5-large", 8))

    with patch.object(ClientManager, "get_client", return_value=mongo.db()):
        with pytest.raises(VectorSpaceMismatchError):
            await storage.initialize()

        assert storage._flush_lock is not None
        assert storage._data is not None

        assert (await storage.drop())["status"] == "success"


@pytest.mark.asyncio
async def test_drop_converges_after_a_same_dimension_model_change(mongo):
    """drop() then attach; the second attach must not refuse."""
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)
    storage = _storage(_Embed("e5-large", 8))

    with patch.object(ClientManager, "get_client", return_value=mongo.db()):
        with pytest.raises(VectorSpaceMismatchError):
            await storage.initialize()

        assert (await storage.drop())["status"] == "success"
        assert _marker(mongo) == ("e5-large", 8)
        # Same dimension: the index is perfectly good, and rebuilding it would
        # cost an Atlas index build for nothing.
        assert mongo.dropped_indexes == []

        await storage.initialize()

    await _initialize(_storage(_Embed("e5-large", 8)), mongo)


@pytest.mark.asyncio
async def test_drop_rebuilds_the_search_index_on_a_dimension_change(mongo):
    """The case the old drop() could not recover from.

    delete_many({}) leaves the search index behind, so the recreate step
    re-read a definition built for the previous dimension and raised the very
    mismatch the drop was meant to clear — and PyMongoError did not catch it.
    """
    mongo.seed_collection(validator=None, index_dim=16)
    storage = _storage(_Embed("bge-m3", 8))

    with patch.object(ClientManager, "get_client", return_value=mongo.db()):
        with pytest.raises(VectorSpaceMismatchError):
            await storage.initialize()

        assert (await storage.drop())["status"] == "success"

        assert mongo.dropped_indexes == [INDEX]
        assert mongo.index_dim() == 8
        assert _marker(mongo) == ("bge-m3", 8)

        # Converges: the attach that used to raise forever now succeeds.
        await storage.initialize()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "namespace, doc_filter, rebuilt",
    [
        pytest.param("entities", False, False, id="entity-index"),
        pytest.param("chunks", True, False, id="chunk-index-with-the-field"),
        # The collection is empty after the clear, so the rebuild the startup
        # avoids costs nothing, and doc_ids then needs no migration.
        pytest.param("chunks", False, True, id="chunk-index-without-the-field"),
        # Atlas still lists the dropped index (DELETING) when the wait ends:
        # the same-dimension index must not pass for the rebuilt one.
        pytest.param("chunks", False, "lingers", id="old-index-still-deleting"),
    ],
)
async def test_drop_without_a_space_change_leaves_the_index_alone(
    mongo, namespace, doc_filter, rebuilt
):
    """The ordinary /documents/clear path must not pay an index rebuild,
    except to give an old chunk index the full_doc_id filter field."""
    name, index = (
        (COLLECTION, INDEX) if namespace == "entities" else (CHUNKS, CHUNKS_INDEX)
    )
    mongo.seed_collection(name, index_dim=8, index=index, doc_filter=doc_filter)
    storage = await _initialize(
        _storage(
            _Embed("bge-m3", 8),
            namespace=namespace,
            meta_fields={"full_doc_id", "content"} if namespace == "chunks" else None,
        ),
        mongo,
    )

    if rebuilt == "lingers":
        mongo.drop_lingers = True
        wait = storage._wait_for_search_index_absent
        storage._wait_for_search_index_absent = lambda name: wait(name, timeout=0)
        with patch.object(ClientManager, "get_client", return_value=mongo.db()):
            result = await storage.drop()
        assert result["status"] == "error" and "still lists" in result["message"]
        assert (mongo.dropped_indexes, mongo.created_indexes) == ([index], [])
        return

    with patch.object(ClientManager, "get_client", return_value=mongo.db()):
        assert (await storage.drop())["status"] == "success"

    assert mongo.dropped_indexes == ([index] if rebuilt else [])
    fields = mongo.search_indexes[index]["latestDefinition"]["fields"]
    assert fields[0]["numDimensions"] == 8
    assert (_FILTER_FIELD in fields) is (namespace == "chunks")
    if namespace == "chunks":
        await storage.query("q", top_k=2, query_embedding=[0.1] * 8, doc_ids=["d"])
        assert "filter" in mongo.pipelines[-1][0]["$vectorSearch"]


# ---------------------------------------------------------------------------
# A denied marker write degrades, it does not refuse
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_denied_collmod_cannot_report_a_recovery_that_did_not_happen(mongo):
    """A denied write leaves the PREVIOUS marker, not no marker.

    The dangerous case: the collection is already marked for model A, the
    operator switches to model B, and the role cannot write the validator.
    drop() deletes every vector, the marker still says A, and the next
    initialize() -- which clear_vector_space_refusal() runs immediately -- is
    refused all over again. Reporting success there would tell the tool to
    rebuild into a collection it is about to be refused from, after the
    destructive work is already done.
    """
    await _initialize(_storage(_Embed("bge-m3", 8)), mongo)
    storage = _storage(_Embed("e5-large", 8))

    with patch.object(ClientManager, "get_client", return_value=mongo.db()):
        with pytest.raises(VectorSpaceMismatchError):
            await storage.initialize()

        mongo.collmod_error = OperationFailure("not authorized to execute collMod")
        result = await storage.drop()

        assert result["status"] == "error"
        assert "marker" in result["message"] or "collMod" in result["message"]
        # And the condition it reports is real: the attach still refuses.
        with pytest.raises(VectorSpaceMismatchError):
            await storage.initialize()


@pytest.mark.asyncio
async def test_drop_preserves_an_operator_defined_validator(mongo):
    """An ordinary /documents/clear must not silently disable validation.

    The marker takes over the schema's ``description`` -- that is the field it
    lives in -- but everything else an operator put on the collection is theirs
    and has to survive. Replacing the validator wholesale would drop their
    rules from every future write, the same hazard OpenSearch's ``put_mapping``
    has with ``_meta``.
    """
    operator_schema = {
        "$jsonSchema": {
            "bsonType": "object",
            "required": ["content"],
            "properties": {"content": {"bsonType": "string"}},
        }
    }
    mongo.seed_collection(validator=operator_schema, index_dim=8)
    storage = await _initialize(_storage(_Embed("bge-m3", 8)), mongo)

    with patch.object(ClientManager, "get_client", return_value=mongo.db()):
        assert (await storage.drop())["status"] == "success"

    schema = mongo.validator_of()["$jsonSchema"]
    assert schema["required"] == ["content"]
    assert schema["properties"] == {"content": {"bsonType": "string"}}
    assert _marker(mongo) == ("bge-m3", 8)


@pytest.mark.asyncio
async def test_a_denied_collmod_on_an_unmarked_collection_still_serves(mongo):
    """A restricted Atlas role must not turn a safeguard into an outage.

    Unmarked is where every collection was before this feature existed: worse
    than marked, far better than a deployment that will not start.
    """
    mongo.seed_collection(validator=None, index_dim=8)
    mongo.collmod_error = OperationFailure("not authorized on admin to execute collMod")
    storage = await _initialize(_storage(_Embed("bge-m3", 8)), mongo)

    with patch.object(ClientManager, "get_client", return_value=mongo.db()):
        result = await storage.drop()

    assert result["status"] == "success"
    assert mongo.validator_of() is None


# ---------------------------------------------------------------------------
# Adoption: the evidence-carrying backfill the attach path refuses to do
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unmarked_collection_reports_adoption_pending(mongo):
    """The state ``test_attaching_is_not_a_backfill`` leaves behind. Someone
    has to end that silence, and it is the probe one layer up."""
    mongo.seed_collection(validator=None, index_dim=8)
    storage = await _initialize(_storage(_Embed("bge-m3", 8)), mongo)

    assert await storage.vector_space_adoption_pending() is True


@pytest.mark.asyncio
async def test_a_marked_collection_reports_nothing_pending(mongo):
    storage = await _initialize(_storage(_Embed("bge-m3", 8)), mongo)

    assert await storage.vector_space_adoption_pending() is False


@pytest.mark.asyncio
async def test_a_process_with_no_model_has_nothing_to_adopt(mongo):
    """Pending must mean someone can act on it: a process that cannot name its
    own model would invite a probe whose result nobody can record."""
    mongo.seed_collection(validator=None, index_dim=8)
    storage = await _initialize(_storage(_Embed(None, 8)), mongo)

    assert await storage.vector_space_adoption_pending() is False


@pytest.mark.asyncio
async def test_adoption_records_the_marker_and_ends_the_silence(mongo):
    mongo.seed_collection(validator=None, index_dim=8)
    storage = await _initialize(_storage(_Embed("bge-m3", 8)), mongo)

    assert await storage.adopt_vector_space() is True
    assert _marker(mongo) == ("bge-m3", 8)
    assert await storage.vector_space_adoption_pending() is False

    peer = _storage(_Embed("e5-large", 8))
    with pytest.raises(VectorSpaceMismatchError):
        await _initialize(peer, mongo)


@pytest.mark.asyncio
async def test_a_denied_collmod_reports_failure_instead_of_raising(mongo):
    """Adoption must never take the process down: a restricted role leaves the
    collection unmarked, which is where every collection was before this
    feature existed. The caller retries at the next start."""
    mongo.seed_collection(validator=None, index_dim=8)
    storage = await _initialize(_storage(_Embed("bge-m3", 8)), mongo)
    mongo.collmod_error = OperationFailure("not authorized to execute collMod")

    assert await storage.adopt_vector_space() is False
    assert mongo.validator_of() is None


# ---------------------------------------------------------------------------
# doc_ids: full_doc_id as a filter field of the chunk index
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "seeded_filter, status, refusal",
    [
        pytest.param(None, None, None, id="new-index-declares-it"),
        pytest.param(False, "READY", "does not declare", id="old-index-left-alone"),
        pytest.param(True, "READY", None, id="migrated-index"),
        # Submitted but not served: Atlas still serves the old definition.
        pytest.param(True, "BUILDING", "does not serve", id="update-still-building"),
        pytest.param(True, "FAILED", "does not serve", id="update-failed"),
        # READY, but one of two hosts still serves a definition without it.
        pytest.param("host-old", "READY", "does not serve", id="host-serves-old"),
        pytest.param("host-new", "READY", None, id="every-host-serves-it"),
        pytest.param(
            "host-unreported", "READY", "does not serve", id="host-unreported"
        ),
        # Another worker's first build: nothing older is served, so the
        # definition counts, and the worker accepts once it is built.
        pytest.param("first-build", "BUILDING", None, id="first-build"),
        # Gone while the server runs: the tool would say "nothing to do".
        pytest.param(False, "READY", "restart the server", id="index-gone"),
    ],
)
async def test_the_chunk_index_filter_field(mongo, seeded_filter, status, refusal):
    """A new chunk index declares full_doc_id; an old one is never updated or
    rebuilt at startup (a rebuild stops every query on the collection), and
    doc_ids is refused on it while unfiltered queries keep working. Only a
    definition Atlas SERVES counts: one still building or whose build failed
    is refused too. The refusal re-reads the index, so once Atlas serves the
    field the next query is accepted without a restart; an accepted query
    reads nothing."""
    if seeded_filter is not None:
        mongo.seed_collection(
            CHUNKS,
            index_dim=8,
            index=CHUNKS_INDEX,
            doc_filter=bool(seeded_filter),
            status=status,
            served_doc_filter={
                "host-old": [True, False],
                "host-new": True,
                "host-unreported": "unreported",
            }.get(seeded_filter),
            queryable=seeded_filter != "first-build",
        )
    storage = await _initialize(
        _storage(
            _Embed("bge-m3", 8),
            namespace="chunks",
            meta_fields={"full_doc_id", "content"},
        ),
        mongo,
    )

    fields = mongo.search_indexes[CHUNKS_INDEX]["latestDefinition"]["fields"]
    assert (_FILTER_FIELD in fields) is (seeded_filter is not False)
    assert (mongo.updated_indexes, mongo.dropped_indexes) == ([], [])
    assert mongo.created_indexes == ([CHUNKS_INDEX] if seeded_filter is None else [])
    vector = [0.1] * 8
    # The route preflight passes: whether the index can filter is query()'s.
    assert storage.doc_filter_unavailable() is None
    if refusal is None:
        mongo.search_indexes[CHUNKS_INDEX]["status"] = "READY"
        listings = mongo._listings
        # The fake fails a filter the served definition lacks, as Atlas does.
        await storage.query(
            "q", top_k=2, query_embedding=vector, doc_ids=["doc-b", "doc-a", "doc-a"]
        )
        stage = mongo.pipelines[-1][0]["$vectorSearch"]
        assert stage["filter"] == {"full_doc_id": {"$in": ["doc-a", "doc-b"]}}
        # An empty selection matches nothing and sends nothing.
        assert (
            await storage.query("q", top_k=2, query_embedding=vector, doc_ids=[]) == []
        )
        assert len(mongo.pipelines) == 1
        assert mongo._listings == listings
    else:
        if refusal == "restart the server":
            mongo.vanish_at_listing = mongo._listings + 1
        with pytest.raises(QueryDocFilterError, match=refusal):
            await storage.query("q", top_k=2, doc_ids=["doc-a"])
        assert (mongo.pipelines, storage.embedding_func.calls) == ([], 0)
        if CHUNKS_INDEX not in mongo.search_indexes:
            return
        await storage.query("q", top_k=2, query_embedding=vector)
        assert "filter" not in mongo.pipelines[-1][0]["$vectorSearch"]
        # The migration lands while the server runs: Atlas now serves the field.
        index = mongo.search_indexes[CHUNKS_INDEX]
        index.pop("statusDetail", None)
        index.update(status="READY", queryable=True)
        if _FILTER_FIELD not in index["latestDefinition"]["fields"]:
            index["latestDefinition"]["fields"].append(_FILTER_FIELD)
        await storage.query("q", top_k=2, query_embedding=vector, doc_ids=["doc-a"])
        stage = mongo.pipelines[-1][0]["$vectorSearch"]
        assert stage["filter"] == {"full_doc_id": {"$in": ["doc-a"]}}
