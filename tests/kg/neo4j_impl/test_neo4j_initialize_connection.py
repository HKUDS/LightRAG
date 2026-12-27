"""``Neo4JStorage.initialize()`` uses the configured database or raises.

The connection loop tries ``NEO4J_DATABASE`` and then the server's default
database. A ``ClientError`` other than ``DatabaseNotFound`` used to be passed
over, so ``initialize()`` either moved to the default database without saying
why or, when both attempts failed, returned with no usable database
(reproduced with a rate-limited login:
``Neo.ClientError.Security.AuthenticationRateLimit``).

The one fallback kept is the documented one: the configured database does not
exist and the server cannot create it (Neo4j Community). Runs without a live
Neo4j: the driver factory is patched.
"""

import asyncio
import logging

import pytest
from neo4j.exceptions import ClientError

from lightrag.kg import neo4j_impl
from lightrag.kg.neo4j_impl import Neo4JStorage
from lightrag.kg.shared_storage import initialize_share_data


pytestmark = pytest.mark.offline

CONFIGURED_DB = "configured-db"
RATE_LIMIT = "Neo.ClientError.Security.AuthenticationRateLimit"
NOT_FOUND = "Neo.ClientError.Database.DatabaseNotFound"
CANNOT_CREATE = "Neo.ClientError.Statement.UnsupportedAdministrationCommand"
FORBIDDEN = "Neo.ClientError.Security.Forbidden"
PROBE = "MATCH (n) RETURN n LIMIT 0"


class _CodedClientError(ClientError):
    """A ``ClientError`` with a chosen code, without the driver's private API."""

    def __init__(self, code: str):
        super().__init__(code)
        self._test_code = code

    @property
    def code(self):
        return self._test_code


class _FakeResult:
    async def data(self):
        return []

    async def consume(self):
        return None


class _FakeSession:
    def __init__(self, driver, database):
        self._driver = driver
        self._database = database

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, **params):
        self._driver.queries.append((self._database, query))
        code = self._driver.errors.get((self._database, " ".join(query.split()[:2])))
        if code is not None:
            raise _CodedClientError(code)
        return _FakeResult()


class _FakeDriver:
    """Raises the code mapped to ``(database, first two query words)``."""

    def __init__(self, errors):
        self.errors = errors
        self.queries = []

    def session(self, database=None, **kwargs):
        return _FakeSession(self, database)


async def _initialize(monkeypatch, driver: _FakeDriver) -> Neo4JStorage:
    monkeypatch.setenv("NEO4J_DATABASE", CONFIGURED_DB)
    monkeypatch.setattr(
        neo4j_impl.AsyncGraphDatabase, "driver", lambda _uri, **kwargs: driver
    )
    initialize_share_data()
    storage = Neo4JStorage(
        namespace="test", global_config={}, embedding_func=None, workspace="test"
    )
    await storage.initialize()
    return storage


@pytest.mark.parametrize(
    ("errors", "expected_code", "expected_queries"),
    [
        pytest.param(
            {(CONFIGURED_DB, "MATCH (n)"): RATE_LIMIT},
            RATE_LIMIT,
            [(CONFIGURED_DB, PROBE)],
            id="probe-error",
        ),
        pytest.param(
            {
                (CONFIGURED_DB, "MATCH (n)"): NOT_FOUND,
                (None, "CREATE DATABASE"): FORBIDDEN,
            },
            FORBIDDEN,
            [
                (CONFIGURED_DB, PROBE),
                (None, f"CREATE DATABASE `{CONFIGURED_DB}` IF NOT EXISTS"),
            ],
            id="create-error",
        ),
    ],
)
async def test_initialize_raises_instead_of_leaving_configured_database(
    monkeypatch, errors, expected_code, expected_queries
):
    """Any error on the configured database other than "not found and cannot
    be created" is raised: the default database is never tried, and no index
    is created anywhere.

    Considered extending ``test_neo4j_keep_alive_setting.py``, the only other
    offline test that runs ``initialize()``: its fake session never fails and
    it pins a driver setting, while this case needs a per-database error and
    asserts on the connection attempts.
    """
    driver = _FakeDriver(errors)

    with pytest.raises(ClientError) as exc_info:
        await _initialize(monkeypatch, driver)

    assert exc_info.value.code == expected_code
    assert driver.queries == expected_queries


async def test_initialize_keeps_default_database_fallback(
    monkeypatch, lightrag_log_records: list[logging.LogRecord]
):
    """A server that cannot create the configured database (Neo4j Community)
    still falls back to the default database, with the existing warning.

    No existing test covers this fallback. It is kept separate from the test
    above because it pins the opposite outcome: a fix that raised on every
    ``ClientError`` would pass that test and fail this one.
    """
    driver = _FakeDriver(
        {
            (CONFIGURED_DB, "MATCH (n)"): NOT_FOUND,
            (None, "CREATE DATABASE"): CANNOT_CREATE,
        }
    )

    storage = await _initialize(monkeypatch, driver)

    assert storage._DATABASE is None
    assert (None, PROBE) in driver.queries
    # The uniqueness constraint goes to the database that is used.
    assert [
        database
        for database, query in driver.queries
        if query.startswith("CREATE CONSTRAINT IF NOT EXISTS FOR (n:`test`)")
    ] == [None]
    assert any(
        "does not support creating databases" in record.getMessage()
        for record in lightrag_log_records
    )


class _LoopBoundResult(_FakeResult):
    def __init__(self, records=()):
        self._records = list(records)

    async def fetch(self, n):
        return self._records[:n]


class _LoopBoundSession:
    def __init__(self, driver, database):
        self._driver = driver
        self._database = database

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, **params):
        if asyncio.get_running_loop() is not self._driver.owning_loop:
            raise RuntimeError(
                "Task got Future <Future pending> attached to a different loop"
            )
        self._driver.queries.append((self._database, query, params))
        if "entity_id: $entity_id" in query and "RETURN n" in query:
            return _LoopBoundResult(
                [{"n": {"entity_id": params["entity_id"], "entity_type": "concept"}}]
            )
        return _LoopBoundResult()


class _LoopBoundDriver:
    """Fake Neo4j driver bound to the event loop that constructed it."""

    def __init__(self, uri, kwargs):
        self.uri = uri
        self.kwargs = dict(kwargs)
        self.owning_loop = asyncio.get_running_loop()
        self.queries = []
        self.close_calls = 0

    def session(self, database=None, **kwargs):
        return _LoopBoundSession(self, database)

    async def close(self):
        self.close_calls += 1
        if asyncio.get_running_loop() is not self.owning_loop:
            raise AssertionError("close() awaited on a different event loop")


def _install_loop_bound_driver_factory(monkeypatch):
    created: list[_LoopBoundDriver] = []

    def factory(uri, **kwargs):
        driver = _LoopBoundDriver(uri, kwargs)
        created.append(driver)
        return driver

    monkeypatch.setenv("NEO4J_URI", "bolt://loop-test.invalid:7687")
    monkeypatch.setenv("NEO4J_USERNAME", "neo4j-user")
    monkeypatch.setenv("NEO4J_PASSWORD", "neo4j-secret")
    monkeypatch.setenv("NEO4J_DATABASE", CONFIGURED_DB)
    monkeypatch.setattr(neo4j_impl.AsyncGraphDatabase, "driver", factory)
    initialize_share_data()
    return created


def test_driver_recreated_after_initializing_loop_closes(monkeypatch):
    """After ``asyncio.run(storage.initialize())`` closes its loop, later
    operations on a new loop recreate the driver with the original settings
    without awaiting ``close()`` on the dead loop's driver.
    """
    created = _install_loop_bound_driver_factory(monkeypatch)
    storage = Neo4JStorage(
        namespace="test", global_config={}, embedding_func=None, workspace="test"
    )

    asyncio.run(storage.initialize())
    assert len(created) == 1
    first_driver = created[0]
    assert first_driver.owning_loop.is_closed()
    # Accessing _driver outside any running loop must not crash or recreate.
    assert storage._driver is first_driver
    assert len(created) == 1

    async def read_twice_and_finalize():
        node_first = await storage.get_node("RAG")
        node_second = await storage.get_node("LightRAG")
        second_driver = storage._driver
        await storage.finalize()
        return node_first, node_second, second_driver

    node_first, node_second, second_driver = asyncio.run(read_twice_and_finalize())

    assert node_first == {"entity_id": "RAG", "entity_type": "concept"}
    assert node_second == {"entity_id": "LightRAG", "entity_type": "concept"}
    assert len(created) == 2
    assert second_driver is created[1]
    assert second_driver is not first_driver
    assert second_driver.uri == first_driver.uri == "bolt://loop-test.invalid:7687"
    assert second_driver.kwargs == first_driver.kwargs
    # The dead loop's driver is never awaited on the new loop; the live one is.
    assert first_driver.close_calls == 0
    assert second_driver.close_calls == 1
    assert storage._driver is None


def test_live_cross_loop_access_raises_runtime_error(monkeypatch):
    """While the initializing loop is still open, accessing or finalizing the
    driver from a different loop raises ``RuntimeError`` without touching the
    live driver.
    """
    created = _install_loop_bound_driver_factory(monkeypatch)
    storage = Neo4JStorage(
        namespace="test", global_config={}, embedding_func=None, workspace="test"
    )

    loop1 = asyncio.new_event_loop()
    loop2 = asyncio.new_event_loop()
    try:
        loop1.run_until_complete(storage.initialize())
        assert len(created) == 1
        live_driver = created[0]
        assert not loop1.is_closed()

        with pytest.raises(RuntimeError, match="event loop"):
            loop2.run_until_complete(storage.get_node("RAG"))

        with pytest.raises(RuntimeError, match="event loop"):
            loop2.run_until_complete(storage.finalize())

        assert len(created) == 1
        assert live_driver.close_calls == 0
        assert storage._raw_driver is live_driver

        # The original loop still owns the driver and can finalize it cleanly.
        loop1.run_until_complete(storage.finalize())
        assert live_driver.close_calls == 1
        assert storage._driver is None
    finally:
        loop2.close()
        loop1.close()


def test_finalize_skips_close_when_driver_loop_is_closed(monkeypatch):
    """``finalize()`` on a new loop after the owning loop closed drops the old
    driver without awaiting ``close()`` or creating a replacement driver.
    """
    created = _install_loop_bound_driver_factory(monkeypatch)
    storage = Neo4JStorage(
        namespace="test", global_config={}, embedding_func=None, workspace="test"
    )

    asyncio.run(storage.initialize())
    assert len(created) == 1
    old_driver = created[0]
    assert old_driver.owning_loop.is_closed()

    asyncio.run(storage.finalize())

    assert len(created) == 1
    assert old_driver.close_calls == 0
    assert storage._raw_driver is None
    assert storage._driver_loop is None
    assert storage._driver is None

    # A second finalize() after cleanup is a safe no-op.
    asyncio.run(storage.finalize())
    assert len(created) == 1
    assert old_driver.close_calls == 0


def test_abandoned_closed_loop_driver_warns_and_runs_defensive_cleanup(
    monkeypatch, lightrag_log_records: list[logging.LogRecord]
):
    """When replacing or dropping a driver bound to a closed loop, emit a
    warning (so repeated asyncio.run() churn is visible) and close any exposed
    synchronous pool/transport sockets defensively without crashing.
    """
    created = _install_loop_bound_driver_factory(monkeypatch)
    storage = Neo4JStorage(
        namespace="test", global_config={}, embedding_func=None, workspace="test"
    )

    asyncio.run(storage.initialize())
    first_driver = created[0]

    closed_sockets = []

    class _FakeSock:
        def __init__(self, name):
            self.name = name

        def close(self):
            closed_sockets.append(self.name)

    class _FakeConn:
        def __init__(self, name):
            self._socket = _FakeSock(name)

    class _FakePool:
        connections = {"addr": [_FakeConn("conn-1")]}

    first_driver._pool = _FakePool()

    asyncio.run(storage.get_node("RAG"))
    assert len(created) == 2
    assert first_driver.close_calls == 0
    assert closed_sockets == ["conn-1"]
    assert any(
        record.levelno >= logging.WARNING
        and "closed" in record.getMessage().lower()
        and "driver" in record.getMessage().lower()
        for record in lightrag_log_records
    )

    # Dropping the second driver in finalize() after its loop closes also warns
    # and tolerates a driver without any internal _pool attribute.
    lightrag_log_records.clear()
    asyncio.run(storage.finalize())
    assert any(
        record.levelno >= logging.WARNING
        and "closed" in record.getMessage().lower()
        and "driver" in record.getMessage().lower()
        for record in lightrag_log_records
    )
