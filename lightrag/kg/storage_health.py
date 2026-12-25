"""Read-only readiness checks shared by storage classes using the same driver."""

from ..constants import DEFAULT_HEALTH_READY_TIMEOUT
from ..exceptions import StorageNotInitializedError


class PostgresHealth:
    def health_check_key(self) -> tuple[int, str | None]:
        if self.db is None:
            return id(self), None
        return id(self.db), None

    async def health_check(
        self, *, timeout: float = DEFAULT_HEALTH_READY_TIMEOUT
    ) -> bool:
        """``SELECT 1`` on a pooled connection of the shared PostgreSQL client."""
        if self.db is None:
            raise StorageNotInitializedError(type(self).__name__)
        await self.db.ping()
        return True


class MongoHealth:
    def health_check_key(self) -> tuple[int, str | None]:
        if self.db is None:
            return id(self), None
        return id(self.db), None

    async def health_check(
        self, *, timeout: float = DEFAULT_HEALTH_READY_TIMEOUT
    ) -> bool:
        """Run the ``ping`` command against this storage's database."""
        if self.db is None:
            raise StorageNotInitializedError(type(self).__name__)
        await self.db.command("ping")
        return True


class OpenSearchHealth:
    def health_check_key(self) -> tuple[int, str | None]:
        if self.client is None:
            return id(self), None
        return id(self.client), None

    async def health_check(
        self, *, timeout: float = DEFAULT_HEALTH_READY_TIMEOUT
    ) -> bool:
        """``ping()`` the OpenSearch cluster; a ``False`` answer is a failure."""
        if self.client is None:
            raise StorageNotInitializedError(type(self).__name__)
        if not await self.client.ping():
            raise ConnectionError("OpenSearch cluster did not answer the ping")
        return True


class RedisHealth:
    def health_check_key(self) -> tuple[int, str | None]:
        if self._redis is None:
            return id(self), None
        return id(self._redis.connection_pool), None

    async def health_check(
        self, *, timeout: float = DEFAULT_HEALTH_READY_TIMEOUT
    ) -> bool:
        """``PING`` the Redis server through this storage's connection pool."""
        if self._redis is None:
            raise StorageNotInitializedError(type(self).__name__)
        await self._redis.ping()
        return True


class GraphDriverHealth:
    def health_check_key(self) -> tuple[int, str | None]:
        if self._driver is None:
            return id(self), None
        return id(self._driver), None

    async def health_check(
        self, *, timeout: float = DEFAULT_HEALTH_READY_TIMEOUT
    ) -> bool:
        """Verify that the driver can reach a server that serves this database."""
        if self._driver is None:
            raise StorageNotInitializedError(type(self).__name__)
        await self._driver.verify_connectivity()
        return True


class CollectionHealth:
    def health_check_key(self) -> tuple[int, str | None]:
        if self._client is None:
            return id(self), None
        return id(self._client), self.final_namespace
