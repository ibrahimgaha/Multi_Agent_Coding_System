"""Cancellation signals shared by the orchestrator, workers and test sandbox."""

import asyncio
from collections.abc import Awaitable
from typing import TypeVar
from uuid import UUID

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.config import Settings
from app.services.workspace import WorkspaceError

T = TypeVar("T")


class TaskStopped(Exception):
    pass


def cancellation_key(task_id: UUID | str) -> str:
    return f"coding:task:cancel:{UUID(str(task_id))}"


async def signal_stop(task_id: UUID, settings: Settings) -> None:
    async with Redis.from_url(settings.redis_url, socket_connect_timeout=1, socket_timeout=1) as r:
        await r.set(cancellation_key(task_id), "1", ex=86400)


async def check_running(task_id: UUID, settings: Settings) -> None:
    try:
        async with Redis.from_url(
            settings.redis_url, socket_connect_timeout=1, socket_timeout=1
        ) as r:
            if await r.exists(cancellation_key(task_id)):
                raise TaskStopped()
    except RedisError:
        raise WorkspaceError("Task cancellation service is unavailable.") from None


async def run_cancellable(task_id: UUID, settings: Settings, work: Awaitable[T], *,
                          required: bool = True) -> T:
    async def watch() -> None:
        async with Redis.from_url(
            settings.redis_url, socket_connect_timeout=1, socket_timeout=1
        ) as r:
            while True:
                try:
                    if await r.exists(cancellation_key(task_id)):
                        raise TaskStopped()
                except RedisError:
                    if required:
                        raise WorkspaceError("Task cancellation service is unavailable.") from None
                    # Planning-only agents have no workspace to modify.
                await asyncio.sleep(0.3)

    task = asyncio.ensure_future(work)
    watcher = asyncio.create_task(watch())
    try:
        done, _ = await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
        if watcher in done:
            await watcher
        return await task
    finally:
        for pending in (task, watcher):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)
