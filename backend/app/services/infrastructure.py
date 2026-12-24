import asyncio
import logging
from collections.abc import Awaitable, Callable
from time import perf_counter

from redis.asyncio import Redis
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from app.core.config import Settings
from app.schemas.system import ServiceHealth

logger = logging.getLogger(__name__)


class Infrastructure:
    def __init__(self, settings: Settings) -> None:
        self.timeout = settings.health_timeout_seconds
        self.database: AsyncEngine = create_async_engine(
            settings.database_url, pool_pre_ping=True, pool_timeout=self.timeout
        )
        self.redis = Redis.from_url(
            settings.redis_url,
            socket_connect_timeout=self.timeout,
            socket_timeout=self.timeout,
        )

    async def close(self) -> None:
        await self.redis.aclose()
        await self.database.dispose()

    async def check_database(self) -> None:
        async with self.database.connect() as connection:
            await connection.execute(text("SELECT 1"))

    async def check_redis(self) -> None:
        if not await self.redis.ping():
            raise RuntimeError("Redis did not acknowledge ping")

    async def _probe(self, name: str, check: Callable[[], Awaitable[None]]) -> ServiceHealth:
        start = perf_counter()
        try:
            async with asyncio.timeout(self.timeout):
                await check()
        except Exception as exc:
            # Avoid logging connection strings or exposing driver errors to clients.
            logger.warning("%s health check failed (%s)", name, type(exc).__name__)
            return ServiceHealth(status="unavailable")
        return ServiceHealth(status="healthy", latency_ms=round((perf_counter() - start) * 1000, 2))

    async def status(self) -> dict[str, ServiceHealth]:
        database, redis = await asyncio.gather(
            self._probe("postgres", self.check_database), self._probe("redis", self.check_redis)
        )
        return {"postgres": database, "redis": redis}
