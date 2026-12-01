"""``Neo4JStorage.initialize()`` must not report success without a connection.

The connection loop tries ``NEO4J_DATABASE`` and then the server's default
database. A ``ClientError`` other than ``DatabaseNotFound`` used to be passed
over on both attempts, so ``initialize()`` returned normally with no usable
database and the first graph operation failed instead (reproduced with a
rate-limited login: ``Neo.ClientError.Security.AuthenticationRateLimit``).

The documented fallback for a server that cannot create the configured
database (Neo4j Community) must keep working. Runs without a live Neo4j: the
driver factory is patched.
"""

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


async def test_initialize_raises_when_no_database_connects(monkeypatch):
    """A rate-limited login fails both attempts: raise, never report success.

    Considered extending ``test_neo4j_keep_alive_setting.py``, the only other
    test that runs ``initialize()``: its fake session never fails and it pins a
    driver setting, while this case needs a per-database error and asserts on
    the connection attempts.
    """
    driver = _FakeDriver(
        {(CONFIGURED_DB, "MATCH (n)"): RATE_LIMIT, (None, "MATCH (n)"): RATE_LIMIT}
    )

    with pytest.raises(ClientError) as exc_info:
        await _initialize(monkeypatch, driver)

    assert exc_info.value.code == RATE_LIMIT
    # Both databases were tried, and no index was created on either.
    assert driver.queries == [
        (CONFIGURED_DB, "MATCH (n) RETURN n LIMIT 0"),
        (None, "MATCH (n) RETURN n LIMIT 0"),
    ]


async def test_initialize_keeps_default_database_fallback(
    monkeypatch, lightrag_log_records: list[logging.LogRecord]
):
    """A server that cannot create the configured database (Neo4j Community)
    still falls back to the default database, with the existing warning.

    No existing test covers this fallback. It is kept separate from the test
    above because it pins the opposite outcome: a fix that raised on every
    ``ClientError`` would pass that test and fail this one. Considered
    ``test_neo4j_keep_alive_setting.py`` for the same reason as above.
    """
    driver = _FakeDriver(
        {
            (CONFIGURED_DB, "MATCH (n)"): NOT_FOUND,
            (None, "CREATE DATABASE"): CANNOT_CREATE,
        }
    )

    storage = await _initialize(monkeypatch, driver)

    assert storage._DATABASE is None
    assert (None, "MATCH (n) RETURN n LIMIT 0") in driver.queries
    assert any(
        "does not support creating databases" in record.getMessage()
        for record in lightrag_log_records
    )
