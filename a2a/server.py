"""A2A server: independent specialist handlers behind an HTTP boundary.

The API mounts this router so the whole system runs from one process, and the
module can also be served on its own port:

    uvicorn a2a.server:app --host 127.0.0.1 --port 8100

In both cases agents reach each other only through POST /a2a/tasks.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from fastapi import APIRouter, FastAPI, HTTPException

from a2a.protocol import PROTOCOL_NAME, A2ATaskRequest, A2ATaskResponse, utcnow
from database.database import get_db
from errors import ServiceError
from logging_setup import stage_log
from models.schemas import Evidence, SpecialistResult

AgentHandler = Callable[[A2ATaskRequest], SpecialistResult]


@dataclass
class AgentRegistration:
    name: str
    description: str
    tasks: list[str] = field(default_factory=list)
    handler: AgentHandler | None = None


_REGISTRY: dict[str, AgentRegistration] = {}
_BUILTINS_LOADED = False


def register_agent(
    name: str,
    handler: AgentHandler,
    *,
    description: str = "",
    tasks: list[str] | None = None,
    replace: bool = True,
) -> None:
    """Register a specialist handler. Tests use this to inject a stub agent."""
    if not replace and name in _REGISTRY:
        raise ValueError(f"Agent '{name}' is already registered")
    _REGISTRY[name] = AgentRegistration(
        name=name,
        description=description,
        tasks=list(tasks or []),
        handler=handler,
    )


def get_registration(name: str) -> AgentRegistration | None:
    return _REGISTRY.get(name)


def registered_agents() -> list[AgentRegistration]:
    return list(_REGISTRY.values())


def register_builtin_agents() -> None:
    """Register the two real NovaCart specialists exactly once per process."""
    global _BUILTINS_LOADED
    if _BUILTINS_LOADED:
        return
    from agents.billing_specialist.agent import billing_specialist
    from agents.product_specialist.agent import product_specialist

    register_agent(
        "product-specialist",
        product_specialist.handle,
        description="NovaCart product setup, features, and troubleshooting specialist",
        tasks=[
            "analyze_product_query",
            "analyze_technical_query",
            "analyze_complaint",
            "analyze_policy_exception",
            "revise_response",
        ],
    )
    register_agent(
        "billing-specialist",
        billing_specialist.handle,
        description="NovaCart billing, invoicing, refunds, and cancellation specialist",
        tasks=[
            "analyze_billing_query",
            "analyze_refund_query",
            "analyze_cancellation_query",
            "analyze_complaint",
            "analyze_policy_exception",
            "revise_response",
        ],
    )
    _BUILTINS_LOADED = True


def _failed(message: A2ATaskRequest, error: str) -> A2ATaskResponse:
    return A2ATaskResponse(
        task_id=message.task_id,
        sender=message.sender,
        receiver=message.receiver,
        task=message.task,
        ticket_id=message.ticket_id,
        status="FAILED",
        error=error,
        timestamp=message.timestamp,
        completed_at=utcnow(),
    )


def dispatch_task(message: A2ATaskRequest) -> A2ATaskResponse:
    registration = _REGISTRY.get(message.receiver)
    if registration is None or registration.handler is None:
        raise ServiceError(
            f"Unknown A2A receiver '{message.receiver}'. "
            f"Registered agents: {sorted(_REGISTRY)}",
            404,
            "unknown_agent",
            message.ticket_id,
        )

    db = get_db()
    db.save_task(
        task_id=message.task_id,
        sender=message.sender,
        receiver=message.receiver,
        task=message.task,
        ticket_id=message.ticket_id,
        payload=message.payload,
        status="RUNNING",
        timestamp=message.timestamp,
    )
    stage_log(
        "A2A",
        f"{message.receiver} received task {message.task_id} for {message.ticket_id}",
    )

    try:
        result = registration.handler(message)
    except ServiceError as exc:
        db.save_task(
            task_id=message.task_id,
            sender=message.sender,
            receiver=message.receiver,
            task=message.task,
            ticket_id=message.ticket_id,
            payload=message.payload,
            status="FAILED",
            timestamp=message.timestamp,
            error=exc.message,
        )
        stage_log("A2A", f"task {message.task_id} failed: {exc.message}", level=40)
        return _failed(message, exc.message)
    except Exception as exc:  # noqa: BLE001 - boundary: log and return a structured failure
        detail = f"{type(exc).__name__}: {exc}"
        db.save_task(
            task_id=message.task_id,
            sender=message.sender,
            receiver=message.receiver,
            task=message.task,
            ticket_id=message.ticket_id,
            payload=message.payload,
            status="FAILED",
            timestamp=message.timestamp,
            error=detail,
        )
        stage_log("A2A", f"task {message.task_id} crashed: {detail}", level=40)
        return _failed(message, detail)

    db.save_task(
        task_id=message.task_id,
        sender=message.sender,
        receiver=message.receiver,
        task=message.task,
        ticket_id=message.ticket_id,
        payload=message.payload,
        status="COMPLETED",
        timestamp=message.timestamp,
        result=result.model_dump(mode="json"),
        evidence=[item.model_dump(mode="json") for item in result.evidence],
    )
    stage_log(
        "A2A",
        f"task {message.task_id} completed by {message.receiver} "
        f"with {len(result.evidence)} evidence chunks",
    )
    return A2ATaskResponse(
        task_id=message.task_id,
        sender=message.sender,
        receiver=message.receiver,
        task=message.task,
        ticket_id=message.ticket_id,
        status="COMPLETED",
        result=result,
        evidence=result.evidence,
        timestamp=message.timestamp,
        completed_at=utcnow(),
    )


router = APIRouter(prefix="/a2a", tags=["a2a"])


@router.get("/agents", summary="List agents that accept A2A tasks")
def list_agents() -> dict:
    return {
        "protocol": PROTOCOL_NAME,
        "agents": [
            {"name": item.name, "description": item.description, "tasks": item.tasks}
            for item in _REGISTRY.values()
        ],
    }


@router.post("/tasks", response_model=A2ATaskResponse, summary="Submit an A2A task")
def create_task(message: A2ATaskRequest) -> A2ATaskResponse:
    return dispatch_task(message)


@router.get(
    "/tasks/{task_id}", response_model=A2ATaskResponse, summary="Read an A2A task"
)
def get_task(task_id: str) -> A2ATaskResponse:
    row = get_db().get_task(task_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"A2A task {task_id} not found")
    result = SpecialistResult.model_validate(row["result"]) if row.get("result") else None
    evidence = [Evidence.model_validate(item) for item in row.get("evidence") or []]
    return A2ATaskResponse(
        task_id=row["task_id"],
        sender=row["sender"],
        receiver=row["receiver"],
        task=row["task"],
        ticket_id=row["ticket_id"],
        status=row["status"],
        result=result,
        evidence=evidence,
        error=row.get("error"),
        timestamp=row["timestamp"],
        completed_at=row["updated_at"] if row["status"] in {"COMPLETED", "FAILED"} else None,
    )


def create_app() -> FastAPI:
    register_builtin_agents()
    application = FastAPI(
        title="NovaCart A2A Service",
        version="1.0.0",
        description="Independent NovaCart specialist agents behind HTTP/JSON A2A.",
    )
    application.include_router(router)

    @application.get("/health", tags=["a2a"])
    def health() -> dict:
        return {"status": "ok", "agents": sorted(_REGISTRY)}

    return application


app = create_app()
