import asyncio
import hashlib
import json
import logging
from uuid import UUID, uuid4

from langgraph.types import Command
from redis.exceptions import RedisError

from app.core.config import Settings
from app.orchestration.graph import build_graph
from app.schemas.tasks import CreateTask, TaskView
from app.services.a2a_client import DevelopmentClient
from app.services.deployment import DeploymentError, validate_branch_name
from app.services.execution import ExecutionService
from app.services.llm import ModelProvider, ProviderUnavailable
from app.services.task_cancellation import signal_stop
from app.services.task_store import TaskError, TaskStore

logger = logging.getLogger(__name__)


class TaskService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.provider = ModelProvider(settings)
        self.agent = DevelopmentClient(settings)
        self.store = TaskStore(settings)
        self.graph = None

    async def ready(self):
        saver = await self.store.ensure()
        if self.graph is None:
            self.graph = build_graph(
                self.provider, self.agent, saver, self.settings.max_clarifications,
                ExecutionService(self.settings) if self.settings.execution_enabled else None,
                self.settings.max_repairs,
            )
        return self.graph

    @staticmethod
    def config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}

    async def create(
        self, body: CreateTask, user_id: str, request_key: UUID | None = None
    ) -> TaskView:
        try:
            self.provider.validate()
        except ProviderUnavailable as exc:
            raise TaskError(503, "provider_unavailable", str(exc)) from None
        graph = await self.ready()
        task_id = uuid4()
        thread_id = f"{user_id}:{task_id}"
        fingerprint = hashlib.sha256(
            json.dumps(body.model_dump(mode="json"), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest() if request_key else None
        stored_id = await self.store.create(
            task_id, user_id, thread_id, body.request, request_key, fingerprint
        )
        if stored_id != task_id:
            logger.info("Task creation replay task_id=%s", stored_id)
            return await self.get(stored_id, user_id)
        logger.info("Task created task_id=%s", task_id)
        state = {
            "task_id": str(task_id),
            "thread_id": thread_id,
            "user_id": user_id,
            "original_request": body.request,
            "acceptance_criteria": body.acceptance_criteria,
            "clarification_questions": [],
            "clarifications": [],
            "plan": None,
            "current_status": "assessing",
            "current_step": "assess",
            "agent_results": [],
            "approval_status": "pending",
            "iteration_count": 0,
            "token_usage": {},
            "error": None,
            "allowed_deletions": body.allowed_deletions,
            "execution": None,
        }
        async with self.store.lock_task(task_id):
            await self.store.find(task_id, user_id)
            return await self.invoke(task_id, user_id, graph, state, self.config(thread_id), state)

    async def invoke(self, task_id, user_id, graph, value, config, fallback) -> TaskView:
        if (await self.store.find(task_id, user_id))["stopped_at"]:
            return TaskView.model_validate({
                **fallback, "current_status": "stopped", "current_step": "stopped"
            })

        async def watch():
            while True:
                await asyncio.sleep(0.3)
                if (await self.store.find(task_id, user_id))["stopped_at"]:
                    return

        invocation = asyncio.create_task(graph.ainvoke(value, config, durability="sync"))
        watcher = asyncio.create_task(watch())
        try:
            done, _ = await asyncio.wait((invocation, watcher), return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                await watcher
                invocation.cancel()
                await asyncio.gather(invocation, return_exceptions=True)
                snapshot = await graph.aget_state(config)
                result = snapshot.values or fallback
            else:
                result = await invocation
                await self.store.record_status(task_id, result["current_status"])
            row = await self.store.find(task_id, user_id)
            if row["stopped_at"]:
                result = {**result, "current_status": "stopped", "current_step": "stopped"}
            return TaskView.model_validate(result)
        finally:
            for pending in (invocation, watcher):
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(invocation, watcher, return_exceptions=True)

    async def get(self, task_id: UUID, user_id: str) -> TaskView:
        row = await self.store.find(task_id, user_id)
        graph = await self.ready()
        snapshot = await graph.aget_state(self.config(row["thread_id"]))
        if not snapshot.values:
            if row["original_request"] is not None and row["last_status"] in {
                "assessing", "stopped"
            }:
                return TaskView(
                    task_id=task_id, user_id=user_id, thread_id=row["thread_id"],
                    original_request=row["original_request"], current_status=row["last_status"],
                    current_step=row["last_status"],
                )
            raise TaskError(503, "checkpoint_unavailable", "Task checkpoint is not available yet.")
        values = dict(snapshot.values)
        if row["stopped_at"]:
            values.update(current_status="stopped", current_step="stopped")
        elif row["last_status"] in {"assessing", "analyzing", "committing"} and values.get(
            "current_status"
        ) in {"awaiting_clarification", "awaiting_approval", "awaiting_commit_approval"}:
            values.update(current_status=row["last_status"])
        return TaskView.model_validate(values)

    async def resume(
        self, task_id: UUID, user_id: str, action: str, value: str | bool | dict
    ) -> TaskView:
        row = await self.store.find(task_id, user_id)
        graph = await self.ready()
        config = self.config(row["thread_id"])
        async with self.store.lock_task(task_id):
            row = await self.store.find(task_id, user_id)
            if row["stopped_at"]:
                raise TaskError(409, "task_stopped", "This task has been stopped.")
            snapshot = await graph.aget_state(config)
            expected = {
                "chat": {"awaiting_clarification"},
                "approve": {"awaiting_approval"},
                "reject": {"awaiting_approval"},
                "deploy": {"awaiting_commit_approval"},
                "reject_deployment": {"awaiting_commit_approval"},
            }.get(action, set())
            if snapshot.values.get("current_status") not in expected or not snapshot.next:
                raise TaskError(409, "invalid_transition", "Task is not awaiting this action.")
            if action == "deploy":
                try:
                    validate_branch_name(value["approval"]["branch"])
                except (DeploymentError, KeyError, TypeError) as exc:
                    raise TaskError(422, "invalid_branch", str(exc) if isinstance(
                        exc, DeploymentError
                    ) else "Invalid deployment approval.") from None
                execution = snapshot.values.get("execution") or {}
                if value["approval"].get("snapshot_digest") != execution.get("snapshot_digest"):
                    raise TaskError(
                        409, "review_changed", "Reload the reviewed task before deploying."
                    )
            status = "assessing" if action == "chat" else (
                "committing" if snapshot.values.get("current_status") == "awaiting_commit_approval"
                else "analyzing"
            )
            await self.store.record_status(task_id, status)
            return await self.invoke(task_id, user_id, graph, Command(resume=value), config,
                                     snapshot.values)

    async def stop(self, task_id: UUID, user_id: str) -> None:
        task = await self.get(task_id, user_id)
        if task.current_status in {
            "completed", "failed", "rejected", "provider_unavailable", "limit_reached"
        }:
            raise TaskError(409, "task_finished", "This task has already finished.")
        try:
            await self.store.stop(task_id, user_id, lambda: signal_stop(task_id, self.settings))
        except RedisError:
            raise TaskError(
                503, "stop_signal_unavailable",
                "The worker stop signal could not be delivered. Check Redis and retry Stop.",
            ) from None

    async def delete(self, task_id: UUID, user_id: str) -> None:
        await self.store.delete(task_id, user_id)

    async def list(self, user_id: str) -> list[TaskView]:
        ids = await self.store.list_ids(user_id)
        tasks = []
        for task_id in ids:
            try:
                tasks.append(await self.get(task_id, user_id))
            except TaskError as exc:
                # A task can be deleted after the index was read.
                if exc.status != 404:
                    raise
        return tasks
