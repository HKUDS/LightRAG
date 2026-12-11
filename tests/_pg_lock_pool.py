"""A fake ``PostgreSQLDB.pool`` for tests that reach
``PGVectorStorage._ensure_doc_filter_index``, which builds the chunk table's
doc_ids index in one transaction under a transaction-scoped advisory lock,
on one pooled connection."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock


class AdvisoryLockPool:
    """``acquire()`` yields one connection whose catalog re-read under the
    lock answers ``valid`` (``None``: no index). ``statements()`` lists what
    ran on the connection; ``in_transaction()`` says whether every statement
    ran inside ``conn.transaction()``."""

    def __init__(self, valid: bool | None = None):
        self.conn = MagicMock()
        self.conn.fetchrow = AsyncMock(
            return_value=None if valid is None else {"valid": valid}
        )
        self._open = False
        self._outside = 0

        async def execute(sql, *args):
            if not self._open:
                self._outside += 1

        self.conn.execute = AsyncMock(side_effect=execute)

        @asynccontextmanager
        async def transaction():
            self._open = True
            try:
                yield
            finally:
                self._open = False

        self.conn.transaction = transaction

    @asynccontextmanager
    async def acquire(self):
        yield self.conn

    def statements(self) -> list[str]:
        return [c.args[0] for c in self.conn.execute.await_args_list]

    def ddl(self) -> list[str]:
        return [s for s in self.statements() if "advisory" not in s]

    def in_transaction(self) -> bool:
        return self._outside == 0
