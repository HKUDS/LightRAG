"""A fake ``PostgreSQLDB.pool`` for tests that reach
``PGVectorStorage._ensure_doc_filter_index``, which builds the chunk table's
doc_ids index under a session advisory lock taken on a pooled connection."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock


class AdvisoryLockPool:
    """``acquire()`` yields one connection whose ``pg_try_advisory_lock``
    answers ``free`` and whose catalog re-read under the lock answers
    ``valid`` (``None``: no index); ``unlocked()`` says whether the lock was
    released, and ``ddl()`` lists the statements run on the connection."""

    def __init__(self, free: bool = True, valid: bool | None = None):
        self.conn = MagicMock()
        self.conn.fetchval = AsyncMock(return_value=free)
        self.conn.fetchrow = AsyncMock(
            return_value=None if valid is None else {"valid": valid}
        )
        self.conn.execute = AsyncMock()

    def ddl(self) -> list[str]:
        return [
            c.args[0]
            for c in self.conn.execute.await_args_list
            if "pg_advisory_unlock" not in c.args[0]
        ]

    @asynccontextmanager
    async def acquire(self):
        yield self.conn

    def unlocked(self) -> bool:
        return any(
            "pg_advisory_unlock" in c.args[0] for c in self.conn.execute.await_args_list
        )
