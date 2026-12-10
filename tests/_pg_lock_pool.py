"""A fake ``PostgreSQLDB.pool`` for tests that reach
``PGVectorStorage._ensure_doc_filter_index``, which builds the chunk table's
doc_ids index under a session advisory lock taken on a pooled connection."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock


class AdvisoryLockPool:
    """``acquire()`` yields one connection whose ``pg_try_advisory_lock``
    answers ``free``; ``unlocked()`` says whether the lock was released."""

    def __init__(self, free: bool = True):
        self.conn = MagicMock()
        self.conn.fetchval = AsyncMock(return_value=free)
        self.conn.execute = AsyncMock()

    @asynccontextmanager
    async def acquire(self):
        yield self.conn

    def unlocked(self) -> bool:
        return any(
            "pg_advisory_unlock" in c.args[0] for c in self.conn.execute.await_args_list
        )
