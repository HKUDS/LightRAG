"""``MemgraphStorage`` holds a uniqueness constraint on ``entity_id``.

Without it two transactions that ``MERGE`` one new entity at the same time
each create it (reproduced on a live Memgraph). With it the later commit is
refused, so the node upserts run again; and a workspace that already holds
duplicates cannot get the constraint, so the instance refuses to start.
Runs without a live Memgraph, on a scripted driver.

Considered ``test_memgraph_storage.py``: its fake session answers every query
with one fixed record and never fails, while these cases need a failure on a
chosen statement or attempt. The statement itself is asserted there, in
``test_initialize_creates_index_on_quoted_label``.
"""

import pytest
from neo4j.exceptions import ClientError

from lightrag.exceptions import GraphEntityIdNotUniqueError
from lightrag.kg import memgraph_impl
from lightrag.kg.memgraph_impl import MemgraphStorage

pytestmark = pytest.mark.offline

VIOLATION = "Unable to commit due to unique constraint violation on :test(entity_id)"


class _Result:
    def __init__(self, rows=()):
        self._rows = list(rows)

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
        driver.statements.append(" ".join(query.split()).split(" (")[0])
        if query.startswith("CREATE CONSTRAINT") and driver.constraint_error:
            raise driver.constraint_error
        if "LIMIT 10" in query:
            return _Result([{"entity_id": i} for i in driver.duplicates[:10]])
        return _Result([{"total": len(driver.duplicates)}])

    async def execute_write(self, work):
        driver = self._driver
        driver.writes += 1
        if driver.write_errors:
            error = driver.write_errors.pop(0)
            if error is not None:
                raise error


class _Driver:
    def __init__(self, constraint_error=None, duplicates=(), write_errors=()):
        self.constraint_error = constraint_error
        self.duplicates = list(duplicates)
        self.write_errors = list(write_errors)
        self.statements: list[str] = []
        self.writes = 0

    def session(self, **kwargs):
        return _Session(self)


def _storage(driver: _Driver) -> MemgraphStorage:
    storage = MemgraphStorage(
        namespace="chunk_entity_relation",
        global_config={},
        embedding_func=None,
        workspace="test",
    )
    storage._driver = driver
    storage._DATABASE = "memgraph"
    return storage


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("duplicates", "expected"),
    [
        pytest.param(
            [f"Entity{i:02d}" for i in range(12)],
            GraphEntityIdNotUniqueError,
            id="duplicates",
        ),
        # Memgraph reports every failure with one generic code, so only the
        # data tells a violated constraint from, say, a missing privilege.
        pytest.param([], ClientError, id="other-failure"),
    ],
)
async def test_a_constraint_that_cannot_be_created_refuses_the_start(
    duplicates, expected
):
    driver = _Driver(constraint_error=ClientError("refused"), duplicates=duplicates)
    storage = _storage(driver)

    with pytest.raises(expected) as exc_info:
        await storage._ensure_entity_id_unique(_Session(driver), "test")

    if expected is GraphEntityIdNotUniqueError:
        # Twelve duplicated ids: ten are named, all are counted.
        error = exc_info.value
        assert (error.storage, error.total, error.sample) == (
            "MemgraphStorage",
            12,
            duplicates[:10],
        )
        assert driver.statements == ["CREATE CONSTRAINT ON", "MATCH", "MATCH"]
    else:
        assert driver.statements == ["CREATE CONSTRAINT ON", "MATCH"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message", "writes"),
    [
        # The MERGE runs again and finds the vertex the other writer created.
        pytest.param(VIOLATION, 2, id="lost-merge-race"),
        # Another constraint on the workspace: permanent, so raised at once.
        pytest.param(
            VIOLATION.replace("entity_id", "external_id"), 1, id="other-constraint"
        ),
    ],
)
@pytest.mark.parametrize(
    ("method", "args"),
    [
        pytest.param("upsert_node", ("A", {"entity_id": "A"}), id="single"),
        pytest.param("upsert_nodes_batch", ([("A", {"entity_id": "A"})],), id="batch"),
    ],
)
async def test_a_node_upsert_runs_again_only_after_a_lost_merge_race(
    monkeypatch, method, args, message, writes
):
    waits = []

    async def no_wait(seconds):
        waits.append(seconds)

    monkeypatch.setattr(memgraph_impl.asyncio, "sleep", no_wait)
    driver = _Driver(write_errors=[ClientError(message), None])
    call = getattr(_storage(driver), method)(*args)

    if writes == 1:
        with pytest.raises(ClientError, match="external_id"):
            await call
    else:
        await call

    assert driver.writes == writes
    assert len(waits) == writes - 1
