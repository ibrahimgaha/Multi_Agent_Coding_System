import asyncio
import sys
from contextlib import asynccontextmanager
from typing import Any
from uuid import UUID

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg import Error as PsycopgError
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.engine import make_url

from app.core.config import Settings


class TaskError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class TaskStore:
    """PostgreSQL task ownership index and durable LangGraph checkpoint pool."""

    def __init__(self, settings: Settings) -> None:
        self.dsn = (
            make_url(settings.database_url)
            .set(drivername="postgresql")
            .render_as_string(hide_password=False)
        )
        self.pool: AsyncConnectionPool | None = None
        self.saver: AsyncPostgresSaver | None = None
        self.initializing = asyncio.Lock()
        self.timeout = settings.health_timeout_seconds

    async def ensure(self) -> AsyncPostgresSaver:
        if sys.platform == "win32" and isinstance(
            asyncio.get_running_loop(), asyncio.ProactorEventLoop
        ):
            raise TaskError(
                503,
                "unsupported_event_loop",
                "On Windows start the API with python -m app.server from the backend directory.",
            )
        async with self.initializing:
            if self.saver is not None:
                return self.saver
            pool = AsyncConnectionPool(
                self.dsn,
                min_size=2,
                max_size=12,
                open=False,
                timeout=self.timeout,
                kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
            )
            try:
                await pool.open(wait=True, timeout=self.timeout)
                saver = AsyncPostgresSaver(pool)
                # Serialize schema initialization across backend processes.
                async with pool.connection() as conn:
                    # Migrations include CREATE INDEX CONCURRENTLY. Keep the lock on an
                    # autocommit connection so the migration cannot wait on our transaction.
                    async with asyncio.timeout(60):
                        while True:
                            cursor = await conn.execute(
                                "SELECT pg_try_advisory_lock(721043811) AS locked"
                            )
                            if (await cursor.fetchone())["locked"]:
                                break
                            await asyncio.sleep(0.1)
                    try:
                        await saver.setup()
                        await conn.execute(
                            "CREATE TABLE IF NOT EXISTS coding_tasks ("
                            "task_id uuid PRIMARY KEY, user_id text NOT NULL, "
                            "thread_id text UNIQUE NOT NULL, "
                            "created_at timestamptz NOT NULL DEFAULT now())"
                        )
                        await conn.execute(
                            "CREATE INDEX IF NOT EXISTS coding_tasks_owner_idx "
                            "ON coding_tasks (user_id, created_at DESC)"
                        )
                        await conn.execute(
                            "ALTER TABLE coding_tasks "
                            "ADD COLUMN IF NOT EXISTS stopped_at timestamptz, "
                            "ADD COLUMN IF NOT EXISTS last_status text, "
                            "ADD COLUMN IF NOT EXISTS original_request text, "
                            "ADD COLUMN IF NOT EXISTS request_key uuid, "
                            "ADD COLUMN IF NOT EXISTS request_hash text"
                        )
                        await conn.execute(
                            "CREATE UNIQUE INDEX IF NOT EXISTS coding_tasks_request_key_idx "
                            "ON coding_tasks (user_id, request_key) WHERE request_key IS NOT NULL"
                        )
                    finally:
                        await conn.execute("SELECT pg_advisory_unlock(721043811)")
            except Exception:
                await pool.close()
                raise TaskError(
                    503,
                    "database_unavailable",
                    "PostgreSQL checkpoint storage is unavailable or could not be initialized.",
                ) from None
            self.pool, self.saver = pool, saver
            return saver

    async def close(self) -> None:
        if self.pool:
            await self.pool.close()

    async def create(self, task_id: UUID, user_id: str, thread_id: str, request: str,
                     request_key: UUID | None = None, request_hash: str | None = None) -> UUID:
        await self.ensure()
        async with self.connection() as conn:
            cursor = await conn.execute(
                "INSERT INTO coding_tasks "
                "(task_id, user_id, thread_id, last_status, original_request, "
                "request_key, request_hash) "
                "VALUES (%s, %s, %s, 'assessing', %s, %s, %s) "
                "ON CONFLICT (user_id, request_key) WHERE request_key IS NOT NULL DO NOTHING "
                "RETURNING task_id",
                (task_id, user_id, thread_id, request, request_key, request_hash),
            )
            if await cursor.fetchone() is not None:
                return task_id
            cursor = await conn.execute(
                "SELECT task_id, request_hash FROM coding_tasks "
                "WHERE user_id = %s AND request_key = %s",
                (user_id, request_key),
            )
            existing = await cursor.fetchone()
            if not existing or existing["request_hash"] != request_hash:
                raise TaskError(
                    409, "idempotency_conflict", "This request key was used for another task."
                )
            return existing["task_id"]

    @asynccontextmanager
    async def connection(self):
        if self.pool is None:
            raise TaskError(503, "database_unavailable", "Checkpoint storage is not initialized.")
        try:
            async with self.pool.connection() as conn:
                yield conn
        except TaskError:
            raise
        except PsycopgError:
            raise TaskError(
                503, "database_unavailable", "PostgreSQL checkpoint storage is unavailable."
            ) from None

    async def find(self, task_id: UUID, user_id: str) -> dict[str, Any]:
        await self.ensure()
        async with self.connection() as conn:
            cursor = await conn.execute(
                "SELECT task_id, user_id, thread_id, stopped_at, last_status, original_request "
                "FROM coding_tasks "
                "WHERE task_id = %s AND user_id = %s",
                (task_id, user_id),
            )
            row = await cursor.fetchone()
        if row is None:
            raise TaskError(404, "task_not_found", "Task not found.")
        return row

    async def list_ids(self, user_id: str) -> list[UUID]:
        await self.ensure()
        async with self.connection() as conn:
            cursor = await conn.execute(
                "SELECT task_id FROM coding_tasks WHERE user_id = %s "
                "ORDER BY created_at DESC LIMIT 50",
                (user_id,),
            )
            return [row["task_id"] for row in await cursor.fetchall()]

    async def record_status(self, task_id: UUID, status: str) -> None:
        async with self.connection() as conn:
            await conn.execute(
                "UPDATE coding_tasks SET last_status = %s WHERE task_id = %s "
                "AND stopped_at IS NULL", (status, task_id),
            )

    async def stop(self, task_id: UUID, user_id: str, signal) -> None:
        await self.ensure()
        async with self.connection() as conn, conn.transaction():
            cursor = await conn.execute(
                "SELECT last_status FROM coding_tasks "
                "WHERE task_id = %s AND user_id = %s FOR UPDATE",
                (task_id, user_id),
            )
            row = await cursor.fetchone()
            if row is None:
                raise TaskError(404, "task_not_found", "Task not found.")
            if row["last_status"] in {
                "completed", "failed", "rejected", "provider_unavailable", "limit_reached",
            }:
                raise TaskError(409, "task_finished", "This task has already finished.")
            if row["last_status"] == "committing":
                raise TaskError(409, "task_committing", "A commit is already in progress.")
            await signal()
            await conn.execute(
                "UPDATE coding_tasks SET stopped_at = COALESCE(stopped_at, now()), "
                "last_status = 'stopped' WHERE task_id = %s", (task_id,),
            )

    async def delete(self, task_id: UUID, user_id: str) -> None:
        row = await self.find(task_id, user_id)
        # Delete the ownership record and its checkpoint data in one transaction.
        async with self.lock_task(task_id) as conn:
            cursor = await conn.execute(
                "SELECT last_status FROM coding_tasks WHERE task_id = %s AND user_id = %s",
                (task_id, user_id),
            )
            current = await cursor.fetchone()
            if current is None:
                raise TaskError(404, "task_not_found", "Task not found.")
            if current["last_status"] in {
                "assessing", "planning", "analyzing", "inspecting", "developing", "testing",
                "reviewing", "repairing", "committing",
            }:
                raise TaskError(409, "task_busy", "Stop the task before deleting it.")
            cursor = await conn.execute(
                "DELETE FROM coding_tasks WHERE task_id = %s AND user_id = %s RETURNING task_id",
                (task_id, user_id),
            )
            if await cursor.fetchone() is None:
                raise TaskError(404, "task_not_found", "Task not found.")
            for table in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                await conn.execute(f"DELETE FROM {table} WHERE thread_id = %s", (row["thread_id"],))

    @asynccontextmanager
    async def lock_task(self, task_id: UUID):
        # A transaction-scoped lock prevents simultaneous resumes across processes.
        key = int.from_bytes(task_id.bytes[:8], "big", signed=True)
        async with self.connection() as conn, conn.transaction():
            cursor = await conn.execute("SELECT pg_try_advisory_xact_lock(%s) AS locked", (key,))
            if not (await cursor.fetchone())["locked"]:
                raise TaskError(409, "task_busy", "This task is already being processed.")
            yield conn
