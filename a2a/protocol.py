"""A2A message contract shared by every agent.

The classifier never imports a specialist class. It builds one of these
messages and POSTs it to /a2a/tasks, where the receiving agent is resolved.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from models.schemas import Evidence, SpecialistResult

A2AStatus = Literal["PENDING", "RUNNING", "COMPLETED", "FAILED"]
PROTOCOL_NAME = "novacart-a2a-http-json/1.0"


def utcnow() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_task_id() -> str:
    return f"TASK-{uuid4().hex[:12].upper()}"


class A2ATaskRequest(BaseModel):
    """Inbound A2A task envelope."""

    model_config = ConfigDict(extra="ignore")

    task_id: str = Field(default_factory=new_task_id, min_length=3, max_length=100)
    sender: str = Field(min_length=1, max_length=100)
    receiver: str = Field(min_length=1, max_length=100)
    task: str = Field(min_length=1, max_length=100)
    ticket_id: str = Field(min_length=1, max_length=100)
    payload: dict[str, Any] = Field(default_factory=dict)
    timestamp: str = Field(default_factory=utcnow)


class A2ATaskResponse(BaseModel):
    """Structured result returned to the sending agent."""

    task_id: str
    sender: str
    receiver: str
    task: str
    ticket_id: str
    status: A2AStatus
    result: SpecialistResult | None = None
    evidence: list[Evidence] = Field(default_factory=list)
    error: str | None = None
    timestamp: str
    completed_at: str | None = None
