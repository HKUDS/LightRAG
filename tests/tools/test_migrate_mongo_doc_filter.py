"""``lightrag-migrate-mongo-doc-filter``: add full_doc_id as a filter field to
an existing MongoDB chunk vector index.

New because the tool is new. Driven against the stateful ``FakeMongo`` of
tests/kg/mongo_impl/test_mongo_vector_space.py, whose ``$vectorSearch`` fails a
filter the SERVED definition lacks (as Atlas does: a submitted definition is
served once the index is READY), so "done" is only reported once a filtered
search really passes.
"""

import pytest

pytest.importorskip("pymongo", reason="pymongo is required for Mongo tool tests")

from pymongo.errors import (  # type: ignore  # noqa: E402
    ExecutionTimeout,
    NetworkTimeout,
    OperationFailure,
)

from lightrag.tools import migrate_mongo_doc_filter as tool  # noqa: E402
from lightrag.tools.migrate_mongo_doc_filter import OUTAGE_WARNING, migrate  # noqa: E402
from tests.kg.mongo_impl.test_mongo_vector_space import FakeMongo  # noqa: E402

pytestmark = pytest.mark.offline

COLLECTION = "test_chunks"
INDEX = "vector_knn_index_test_chunks"
FILTER_FIELD = {"type": "filter", "path": "full_doc_id"}
UNSUPPORTED = OperationFailure('"mappings" is required')


async def _migrate(mongo, *, recreate=False, confirmed=True, timeout=0.2):
    said: list[str] = []
    asked: list[bool] = []

    def confirm():
        asked.append(True)
        return confirmed

    code = await migrate(
        mongo.db(),
        "test",
        recreate=recreate,
        confirm=confirm,
        timeout=timeout,
        interval=0,
        say=said.append,
    )
    return code, "\n".join(said), asked


def _fields(mongo, index=INDEX):
    return mongo.search_indexes[index]["latestDefinition"]["fields"]


def _seed(mongo, **kwargs):
    mongo.seed_collection(COLLECTION, index_dim=8, index=INDEX, **kwargs)


@pytest.mark.parametrize(
    "seed, message, probes",
    [
        pytest.param(None, "collection does not exist", 0, id="no-collection"),
        pytest.param({}, "index does not exist", 0, id="no-index"),
        # Served already: proven by a filtered search, not by the definition.
        pytest.param(
            {"index_dim": 8, "doc_filter": True},
            "nothing to do",
            1,
            id="already-served",
        ),
    ],
)
async def test_nothing_to_migrate_changes_nothing(seed, message, probes):
    mongo = FakeMongo()
    if seed is not None:
        mongo.seed_collection(COLLECTION, index=INDEX, **seed)

    code, out, _ = await _migrate(mongo, recreate=True)

    assert code == 0 and message in out
    assert (mongo.updated_indexes, mongo.dropped_indexes, mongo.created_indexes) == (
        [],
        [],
        [],
    )
    assert len(mongo.pipelines) == probes


@pytest.mark.parametrize(
    "override, collection, index, failed",
    [
        pytest.param(None, COLLECTION, INDEX, False, id="workspace"),
        # Named as the server names it: MONGODB_WORKSPACE overrides.
        pytest.param(
            "other",
            "other_chunks",
            "vector_knn_index_other_chunks",
            False,
            id="override",
        ),
        # A build with the field that FAILED earlier: without --recreate it
        # is submitted again in place, not answered with an outage.
        pytest.param(None, COLLECTION, INDEX, True, id="failed-build-retried"),
    ],
)
async def test_the_in_place_update_adds_the_field_and_is_proven(
    override, collection, index, failed, monkeypatch
):
    if override:
        monkeypatch.setenv("MONGODB_WORKSPACE", override)
    else:
        monkeypatch.delenv("MONGODB_WORKSPACE", raising=False)
    mongo = FakeMongo()
    mongo.seed_collection(
        collection,
        index_dim=8,
        index=index,
        **({"doc_filter": True, "status": "FAILED"} if failed else {}),
    )

    code, out, asked = await _migrate(mongo)

    assert code == 0 and "Done" in out
    assert ("retrying it in place" in out) is failed
    assert mongo.updated_indexes == [index]
    assert mongo.dropped_indexes == [] and asked == []
    # The vector field is kept as it was; the filter field is added.
    assert _fields(mongo, index) == [
        {
            "type": "vector",
            "path": "vector",
            "numDimensions": 8,
            "similarity": "cosine",
        },
        FILTER_FIELD,
    ]
    # The proof: a filtered $vectorSearch ran against the updated index.
    assert "filter" in mongo.pipelines[-1][0]["$vectorSearch"]


@pytest.mark.parametrize(
    "start, recreate, confirmed, create, code, declared",
    [
        pytest.param("refused", False, True, None, 1, False, id="not-asked-for"),
        pytest.param("refused", True, False, None, 1, False, id="not-confirmed"),
        pytest.param("refused", True, True, None, 0, True, id="recreated"),
        # The create fails: the index stays dropped, and the tool says so.
        pytest.param("refused", True, True, "fails", 1, None, id="create-failed"),
        # A server (re)starting meanwhile created it, with the filter field.
        pytest.param("refused", True, True, "raced", 0, True, id="created-by-a-server"),
        # An earlier build with the field FAILED and --recreate: dropped and
        # rebuilt without another retry (Atlas would accept that one: a
        # retry would never drop).
        pytest.param("failed", True, True, None, 0, True, id="failed-build-recreated"),
    ],
)
async def test_a_blocked_update_recreates_only_when_asked_and_confirmed(
    start, recreate, confirmed, create, code, declared
):
    mongo = FakeMongo()
    if start == "refused":
        # As on Atlas Local, where this refusal was seen: no version field.
        _seed(mongo, version=None)
        mongo.update_error = UNSUPPORTED
    else:
        _seed(mongo, doc_filter=True, status="FAILED")
    if create:
        mongo.create_error = OperationFailure("create failed")
        mongo.create_raced = create == "raced"

    # A recreated index builds first (PENDING, not queryable): success needs
    # the wait to outlast that, not just the definition to declare the field.
    mongo.build_listings = 1

    result, out, asked = await _migrate(mongo, recreate=recreate, confirmed=confirmed)

    assert result == code
    # The outage is stated whether or not the operator goes ahead.
    assert OUTAGE_WARNING in out
    assert asked == ([True] if recreate else [])
    assert mongo.dropped_indexes == ([INDEX] if recreate and confirmed else [])
    assert mongo.updated_indexes == []
    if declared is None:
        assert INDEX not in mongo.search_indexes
        assert "fail until it exists" in out
    else:
        assert (FILTER_FIELD in _fields(mongo)) is declared


@pytest.mark.parametrize(
    "error, seed, lands, code",
    [
        # No answer and nothing landed: never followed by a drop.
        pytest.param(NetworkTimeout, {}, False, 1, id="lost"),
        # The reply was lost after Atlas applied it: wait for the build.
        pytest.param(NetworkTimeout, {}, True, 0, id="landed"),
        # With no version reported (Atlas Local), a newly declared field
        # shows that it landed.
        pytest.param(
            NetworkTimeout, {"version": None}, True, 0, id="landed-no-version"
        ),
        # A time limit is an OperationFailure, not a refusal: never followed
        # by a drop when it does not show (landed ones are waited for above).
        pytest.param(ExecutionTimeout, {}, False, 1, id="time-limit-unseen"),
        # Retrying a FAILED build that already declares the field (only
        # without --recreate): only a moved definition version shows the
        # retry landed.
        pytest.param(
            NetworkTimeout,
            {"doc_filter": True, "status": "FAILED"},
            False,
            1,
            id="retry-lost",
        ),
        # ... and with no version (Atlas Local) nothing shows that it did.
        pytest.param(
            NetworkTimeout,
            {"doc_filter": True, "status": "FAILED", "version": None},
            False,
            1,
            id="retry-lost-no-version",
        ),
    ],
)
async def test_an_unanswered_update_is_never_followed_by_a_drop(
    error, seed, lands, code
):
    retry = seed.get("doc_filter", False)
    mongo = FakeMongo()
    _seed(mongo, **seed)
    mongo.update_error = error("timed out")
    mongo.update_lands = lands

    # A zero timeout: a wrong "landed" must not spin on the FAILED status.
    result, out, asked = await _migrate(mongo, recreate=not retry, timeout=0)

    assert result == code
    assert ("got no answer" in out) is (code == 1)
    assert (mongo.dropped_indexes, asked) == ([], [])
    assert (FILTER_FIELD in _fields(mongo)) is (lands or retry)


@pytest.mark.parametrize(
    "seed, build, lag, message",
    [
        # Still building: a timeout is not success, and neither is a rerun
        # that finds the field submitted but not served.
        pytest.param({}, "BUILDING", False, "keep waiting", id="timeout"),
        pytest.param(
            {"doc_filter": True, "status": "BUILDING"},
            None,
            False,
            "keep waiting",
            id="rerun",
        ),
        # A recreated index whose build FAILED stops at once, not with the
        # timeout's "keep waiting" (a zero timeout: a regression must not
        # spin); the version from before the drop says nothing about it.
        pytest.param(
            {"status": "FAILED"},
            "FAILED",
            "refused",
            "build FAILED",
            id="recreated-failed",
        ),
        # Already FAILED before this run's update: a failure stops the wait
        # once the version moved ...
        pytest.param(
            {"status": "FAILED"}, "FAILED", False, "build FAILED", id="new-failure"
        ),
        # ... never on the failure still listed from before.
        pytest.param(
            {"status": "FAILED"}, "FAILED", True, "keep waiting", id="old-failure"
        ),
    ],
)
async def test_an_unserved_field_is_not_reported_as_done(seed, build, lag, message):
    mongo = FakeMongo()
    _seed(mongo, **seed)
    if build:
        mongo.build_status = build
    refused = lag == "refused"
    if refused:
        mongo.update_error = UNSUPPORTED
    mongo.update_bumps_version = lag is not True

    code, out, _ = await _migrate(mongo, recreate=refused, timeout=0)

    assert code == 1 and message in out and "Done" not in out
    assert ("build FAILED" in out) is (message == "build FAILED")
    assert mongo.updated_indexes == ([INDEX] if build and not refused else [])
    assert mongo.dropped_indexes == ([INDEX] if refused else [])
    assert mongo.pipelines == []


async def test_an_index_dropped_while_waiting_stops_the_wait():
    """Gone after it was seen: nothing to wait for, and only a server start
    creates it again (a short timeout: a regression waits it out)."""
    mongo = FakeMongo()
    _seed(mongo, doc_filter=True, status="BUILDING")
    # Listing 1 reads the index, 2 is the wait's first look, 3 finds it gone.
    mongo.vanish_at_listing = 3

    code, out, _ = await _migrate(mongo, timeout=0.2)

    assert code == 1 and "disappeared" in out and "Restart the server" in out
    assert mongo.pipelines == []


@pytest.mark.parametrize(
    "served", [True, False], ids=["already-served", "after-update"]
)
async def test_a_failed_probe_is_reported_not_raised(served):
    mongo = FakeMongo()
    _seed(mongo, doc_filter=served)
    mongo.aggregate_error = OperationFailure("probe failed")

    code, out, _ = await _migrate(mongo)

    assert code == 1 and "filtered search failed: probe failed" in out


async def test_an_index_without_a_vector_field_is_left_alone():
    mongo = FakeMongo()
    _seed(mongo)
    mongo.search_indexes[INDEX]["latestDefinition"]["fields"] = []

    code, out, _ = await _migrate(mongo, recreate=True)

    assert code == 1 and "no vector field" in out
    assert (mongo.updated_indexes, mongo.dropped_indexes) == ([], [])


async def test_a_drop_that_does_not_finish_creates_nothing():
    mongo = FakeMongo()
    _seed(mongo)
    mongo.update_error = UNSUPPORTED
    mongo.drop_lingers = True

    code, out, _ = await _migrate(mongo, recreate=True, timeout=0)

    assert code == 1 and "still listed" in out
    assert mongo.created_indexes == []


def test_recreate_without_a_terminal_is_refused(monkeypatch, capsys):
    monkeypatch.setattr(tool.sys.stdin, "isatty", lambda: False)
    asked = []
    monkeypatch.setattr("builtins.input", lambda *_: asked.append(1) or "recreate")

    assert tool._ask() is False
    assert asked == [] and "--yes" in capsys.readouterr().out
