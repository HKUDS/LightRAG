"""``Neo4JStorage`` holds a uniqueness constraint on ``entity_id`` or refuses to start.

The graph reads assume one vertex per ``entity_id``. Nothing enforced that
before: the property had a plain index only. ``_ensure_entity_id_unique`` runs
at startup, replaces that index with the constraint, and raises
``GraphEntityIdNotUniqueError`` when the workspace already holds duplicates.
Runs without a live Neo4j, on a scripted driver.

Considered ``test_neo4j_initialize_connection.py``: its fake answers every
query with no rows and fails by database, while these cases need rows per
statement and a failure on a chosen attempt.
"""

import pytest
from neo4j.exceptions import ClientError, TransientError

from lightrag.exceptions import GraphEntityIdNotUniqueError
from lightrag.kg.neo4j_impl import Neo4JStorage

pytestmark = pytest.mark.offline

# A backtick is doubled where the label is interpolated and bound as it is.
WORKSPACE = "spa`ce"
LABEL = "spa``ce"
CREATE = (
    f"CREATE CONSTRAINT IF NOT EXISTS FOR (n:`{LABEL}`) REQUIRE n.entity_id IS UNIQUE"
)
# A user may have named the index; a backtick in the name is doubled too.
LEGACY_INDEX = {"name": "entity`id", "owningConstraint": None}
FORBIDDEN = "Neo.ClientError.Security.Forbidden"
DEADLOCK = "Neo.TransientError.Transaction.DeadlockDetected"


def _coded(base, code):
    class _Coded(base):
        @property
        def code(self):
            return code

    return _Coded(code)


class _Result:
    def __init__(self, rows):
        self._rows = rows

    async def data(self):
        return self._rows

    async def consume(self):
        return None


class _Session:
    def __init__(self, driver):
        self._driver = driver

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def run(self, query, **params):
        driver = self._driver
        statement = " ".join(query.split())
        if statement.startswith("SHOW INDEXES"):
            # The catalog holds the raw label, and relationship indexes too.
            assert params == {"label": WORKSPACE}
            assert "WHERE entityType = 'NODE' AND labelsOrTypes = [$label]" in statement
            # Only the range index competes with the constraint: a text index
            # on the property must not be selected, and so not dropped.
            assert "AND type = 'RANGE'" in statement
            return _Result(driver.indexes)
        if statement.startswith("MATCH"):
            # Two bounded queries: ten ids at most, then a count. Neither
            # collects the duplicated ids on the server.
            assert "collect(" not in statement
            driver.duplicate_queries.append(statement.split("RETURN ")[1])
            if statement.endswith("LIMIT 10"):
                return _Result([{"entity_id": i} for i in driver.duplicates[:10]])
            return _Result([{"total": len(driver.duplicates)}])
        driver.writes.append(statement)
        if statement.startswith("CREATE CONSTRAINT") and driver.create_errors:
            error = driver.create_errors.pop(0)
            if error is not None:
                raise error
        return _Result([])


class _Driver:
    def __init__(self, indexes=(), duplicates=(), create_errors=()):
        self.indexes = list(indexes)
        self.duplicates = list(duplicates)
        self.duplicate_queries: list[str] = []
        self.create_errors = list(create_errors)
        self.writes: list[str] = []

    def session(self, **kwargs):
        assert kwargs == {"database": "neo4j"}
        return _Session(self)


def _storage(driver: _Driver) -> Neo4JStorage:
    storage = Neo4JStorage(
        namespace="chunk_entity_relation",
        global_config={},
        embedding_func=None,
        workspace=WORKSPACE,
    )
    storage._driver = driver
    return storage


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("indexes", "expected_writes"),
    [
        pytest.param([], [CREATE], id="new-workspace"),
        # Neo4j refuses the constraint while a plain index is on the property.
        pytest.param(
            [LEGACY_INDEX],
            ["DROP INDEX `entity``id` IF EXISTS", CREATE],
            id="legacy-index",
        ),
        pytest.param(
            [
                {
                    "name": "constraint_f341cdef",
                    "owningConstraint": "constraint_f341cdef",
                }
            ],
            [],
            id="already-constrained",
        ),
    ],
)
async def test_the_constraint_replaces_the_plain_index(indexes, expected_writes):
    driver = _Driver(indexes=indexes)

    await _storage(driver)._ensure_entity_id_unique("neo4j", LABEL)

    assert driver.writes == expected_writes


@pytest.mark.asyncio
async def test_duplicates_refuse_the_start_before_anything_changes():
    ids = [f"Entity{i:02d}" for i in range(12)]
    driver = _Driver(indexes=[LEGACY_INDEX], duplicates=ids)

    with pytest.raises(GraphEntityIdNotUniqueError) as exc_info:
        await _storage(driver)._ensure_entity_id_unique("neo4j", LABEL)

    error = exc_info.value
    # Twelve duplicated ids: ten are named, all are counted.
    assert (error.total, error.sample, error.workspace_label) == (12, ids[:10], LABEL)
    assert "'Entity00', 'Entity01'" in str(error) and "(first 10)" in str(error)
    assert driver.duplicate_queries == ["entity_id LIMIT 10", "count(*) AS total"]
    # The listing query it prints skips vertices without an entity_id, which
    # the constraint allows and which did not cause the refusal.
    assert f"MATCH (n:`{LABEL}`) WHERE n.entity_id IS NOT NULL WITH" in str(error)
    # The plain index is still there: the refused workspace stays as it was.
    assert driver.writes == []


@pytest.mark.asyncio
async def test_a_lost_race_checks_again():
    """Several instances starting at once collide on the schema change. Seen on
    a live server: a deadlock on the schema lock, the plain index already
    dropped, the plain index recreated. Any of them takes the same path."""
    driver = _Driver(create_errors=[_coded(TransientError, DEADLOCK), None])

    await _storage(driver)._ensure_entity_id_unique("neo4j", LABEL)

    assert driver.writes == [CREATE, CREATE]


@pytest.mark.asyncio
async def test_a_failure_that_persists_is_raised():
    driver = _Driver(create_errors=[_coded(ClientError, FORBIDDEN)] * 9)

    with pytest.raises(ClientError) as exc_info:
        await _storage(driver)._ensure_entity_id_unique("neo4j", LABEL)

    assert exc_info.value.code == FORBIDDEN
    assert driver.writes == [CREATE] * 5
