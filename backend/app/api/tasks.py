import hashlib
import re
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Request, Response

from app.schemas.execution import DeploymentApproval
from app.schemas.tasks import ChatMessage, CreateTask, Plan, TaskView
from app.services.task_store import TaskError
from app.services.tasks import TaskService

router = APIRouter(prefix="/api/v1", tags=["tasks"])


def workspace_user(x_workspace_key: Annotated[str | None, Header()] = None) -> str:
    if not x_workspace_key or not re.fullmatch(r"[0-9a-f]{64}", x_workspace_key):
        raise TaskError(401, "workspace_key_required", "Provide a 32-byte hex workspace key.")
    return hashlib.sha256(bytes.fromhex(x_workspace_key)).hexdigest()


User = Annotated[str, Depends(workspace_user)]


def service(request: Request) -> TaskService:
    return request.app.state.tasks


@router.post("/tasks", response_model=TaskView, status_code=201)
async def create_task(
    body: CreateTask, request: Request, user: User,
    idempotency_key: Annotated[UUID | None, Header(alias="Idempotency-Key")] = None,
) -> TaskView:
    return await service(request).create(body, user, idempotency_key)


@router.get("/tasks", response_model=list[TaskView])
async def list_tasks(request: Request, user: User) -> list[TaskView]:
    return await service(request).list(user)


@router.get("/tasks/{task_id}", response_model=TaskView)
async def get_task(task_id: UUID, request: Request, user: User) -> TaskView:
    return await service(request).get(task_id, user)


@router.post("/tasks/{task_id}/stop", status_code=204)
async def stop_task(task_id: UUID, request: Request, user: User) -> Response:
    await service(request).stop(task_id, user)
    return Response(status_code=204)


@router.delete("/tasks/{task_id}", status_code=204)
async def delete_task(task_id: UUID, request: Request, user: User) -> Response:
    await service(request).delete(task_id, user)
    return Response(status_code=204)


@router.get("/tasks/{task_id}/plan", response_model=Plan)
async def get_plan(task_id: UUID, request: Request, user: User) -> Plan:
    task = await service(request).get(task_id, user)
    if task.plan is None:
        raise TaskError(409, "plan_not_ready", "This task has no plan yet.")
    return task.plan


@router.post("/tasks/{task_id}/approve", response_model=TaskView)
async def approve(task_id: UUID, request: Request, user: User) -> TaskView:
    return await service(request).resume(task_id, user, "approve", True)


@router.post("/tasks/{task_id}/reject", response_model=TaskView)
async def reject(task_id: UUID, request: Request, user: User) -> TaskView:
    return await service(request).resume(task_id, user, "reject", False)


@router.post("/tasks/{task_id}/deploy", response_model=TaskView)
async def deploy(task_id: UUID, body: DeploymentApproval, request: Request, user: User) -> TaskView:
    return await service(request).resume(
        task_id, user, "deploy", {"action": "deploy", "approval": body.model_dump()}
    )


@router.post("/tasks/{task_id}/reject-deployment", response_model=TaskView)
async def reject_deployment(task_id: UUID, request: Request, user: User) -> TaskView:
    return await service(request).resume(task_id, user, "reject_deployment", {"action": "reject"})


@router.post("/chat", response_model=TaskView)
async def chat(body: ChatMessage, request: Request, user: User) -> TaskView:
    return await service(request).resume(body.task_id, user, "chat", body.message)
