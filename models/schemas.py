"""Pydantic contracts for tickets, specialists, and policy review."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Category = Literal[
    "PRODUCT",
    "BILLING",
    "REFUND",
    "CANCELLATION",
    "TECHNICAL",
    "COMPLAINT",
    "POLICY_EXCEPTION",
    "UNKNOWN",
]
Priority = Literal["LOW", "MEDIUM", "HIGH"]
TicketStatus = Literal[
    "RECEIVED",
    "CLASSIFIED",
    "ASSIGNED",
    "SPECIALIST_PROCESSING",
    "POLICY_REVIEW",
    "SUPERVISOR_REVIEW",
    "APPROVED",
    "REJECTED",
    "RESPONDED",
    "RESOLVED",
    "ESCALATED",
]
ViolationType = Literal[
    "UNSUPPORTED_PROMISE",
    "POLICY_VIOLATION",
    "FABRICATED_GUARANTEE",
    "INCORRECT_REFUND",
    "INCORRECT_TIMELINE",
    "UNAUTHORIZED_EXCEPTION",
    "MISSING_EVIDENCE",
    "UNSAFE_CLAIM",
]
_VIOLATION_TYPES = set(ViolationType.__args__)  # type: ignore[attr-defined]
_CATEGORIES = set(Category.__args__)  # type: ignore[attr-defined]


def _clamp_confidence(value: object, default: float = 0.5) -> float:
    """LLMs sometimes return null, a percentage, or a non-numeric string."""
    if value is None:
        return default
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    if number > 1:
        number = number / 100
    return max(0.0, min(1.0, number))


class Evidence(BaseModel):
    source: str
    section: str
    text: str
    score: float | None = None


class TicketCreate(BaseModel):
    customer_name: str = Field(min_length=1, max_length=200)
    query: str = Field(min_length=1, max_length=8000)
    customer_email: str | None = None

    @field_validator("customer_name", "query")
    @classmethod
    def strip_required(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be empty")
        return value

    @field_validator("customer_email")
    @classmethod
    def strip_email(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class LLMClassification(BaseModel):
    model_config = ConfigDict(extra="ignore")

    category: Category
    intent: str = "unspecified"
    priority: Priority = "MEDIUM"
    requires_specialist: bool = True
    requires_escalation: bool = False
    exception_requested: bool = False
    confidence: float = 0.5

    @field_validator("category", mode="before")
    @classmethod
    def norm_category(cls, value: object) -> str:
        text = str(value).strip().upper().replace("-", "_").replace(" ", "_")
        if text not in _CATEGORIES:
            raise ValueError(f"category must be one of {sorted(_CATEGORIES)}")
        return text

    @field_validator("priority", mode="before")
    @classmethod
    def norm_priority(cls, value: object) -> str:
        text = str(value).strip().upper()
        if text not in {"LOW", "MEDIUM", "HIGH"}:
            return "MEDIUM"
        return text

    @field_validator("intent", mode="before")
    @classmethod
    def norm_intent(cls, value: object) -> str:
        text = str(value or "unspecified").strip().lower().replace(" ", "_").replace("-", "_")
        return text or "unspecified"

    @field_validator("confidence", mode="before")
    @classmethod
    def norm_confidence(cls, value: object) -> float:
        return _clamp_confidence(value)


class Classification(BaseModel):
    ticket_id: str
    category: Category
    intent: str
    priority: Priority
    requires_specialist: bool
    requires_escalation: bool
    exception_requested: bool
    confidence: float = Field(ge=0, le=1)
    specialist: str | None = None
    task: str | None = None


class SpecialistLLMOutput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    answer: str
    confidence: float = 0.5
    requires_escalation: bool = False

    @field_validator("answer")
    @classmethod
    def answer_not_empty(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("answer is empty")
        return value

    @field_validator("confidence", mode="before")
    @classmethod
    def norm_confidence(cls, value: object) -> float:
        return _clamp_confidence(value)


class SpecialistResult(BaseModel):
    answer: str
    evidence: list[Evidence]
    confidence: float = Field(ge=0, le=1)
    requires_escalation: bool
    insufficient_evidence: bool = False


class Violation(BaseModel):
    type: ViolationType
    description: str


class LLMPolicyReview(BaseModel):
    model_config = ConfigDict(extra="ignore")

    compliant: bool
    violations: list[Violation] = Field(default_factory=list)
    corrected_response: str = ""
    requires_supervisor: bool = True
    exception_requested: bool = False
    notes: str = ""

    @field_validator("violations", mode="before")
    @classmethod
    def coerce_violations(cls, value: object) -> list[dict[str, str]]:
        if not value:
            return []
        if not isinstance(value, list):
            raise ValueError("violations must be a list")
        cleaned: list[dict[str, str]] = []
        for item in value:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type", "POLICY_VIOLATION")).strip().upper().replace(" ", "_")
            if kind not in _VIOLATION_TYPES:
                kind = "POLICY_VIOLATION"
            description = str(item.get("description", "")).strip() or "Policy reviewer flagged this response."
            cleaned.append({"type": kind, "description": description})
        return cleaned


class PolicyReview(BaseModel):
    compliant: bool
    violations: list[Violation]
    corrected_response: str
    requires_supervisor: bool
    exception_requested: bool
    notes: str = ""
    evidence: list[Evidence] = Field(default_factory=list)


class TicketEvent(BaseModel):
    status: str
    message: str
    created_at: str


class Ticket(BaseModel):
    ticket_id: str
    customer_name: str
    customer_email: str | None = None
    query: str
    status: TicketStatus
    category: str | None = None
    intent: str | None = None
    priority: str | None = None
    confidence: float | None = None
    requires_specialist: bool | None = None
    requires_escalation: bool | None = None
    exception_requested: bool = False
    assigned_agent: str | None = None
    a2a_task_id: str | None = None
    specialist_response: SpecialistResult | None = None
    policy_review: PolicyReview | None = None
    approval_state: str = "NOT_REQUESTED"
    supervisor_name: str | None = None
    supervisor_notes: str | None = None
    revision_notes: str | None = None
    draft_response: str | None = None
    final_response: str | None = None
    created_at: str
    updated_at: str
    events: list[TicketEvent] = Field(default_factory=list)


class ClassifyRequest(BaseModel):
    ticket_id: str = Field(min_length=1)


class PolicyReviewRequest(BaseModel):
    ticket_id: str = Field(min_length=1)


class SupervisorDecisionRequest(BaseModel):
    ticket_id: str = Field(min_length=1)
    decision: Literal["APPROVE", "REJECT", "REVISE"]
    supervisor_name: str = Field(min_length=2, max_length=200)
    notes: str | None = None

    @field_validator("decision", mode="before")
    @classmethod
    def norm_decision(cls, value: object) -> str:
        text = str(value).strip().upper()
        if text not in {"APPROVE", "REJECT", "REVISE"}:
            raise ValueError("decision must be APPROVE, REJECT, or REVISE")
        return text

    @field_validator("supervisor_name")
    @classmethod
    def strip_name(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 2:
            raise ValueError("supervisor_name is required")
        return value

    @field_validator("notes")
    @classmethod
    def strip_notes(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = value.strip()
        return value or None


class ErrorBody(BaseModel):
    error: str
    detail: str
    ticket_id: str | None = None


class HealthResponse(BaseModel):
    status: str
    ready: bool
    ollama: str
    ollama_model: str
    database: str
    chroma: str
    knowledge_chunks: int
    n8n: str
    detail: str | None = None
    supervisor_auth: str = "open"


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    collection: str
    embedding_provider: str


class A2ATaskSummary(BaseModel):
    """Compact view of an A2A task for the classification response."""

    task_id: str
    receiver: str
    task: str
    status: str
    evidence_count: int = 0
    error: str | None = None


class ClassifyResponse(BaseModel):
    ticket_id: str
    classification: Classification
    a2a_task: A2ATaskSummary | None = None
    ticket_status: TicketStatus


class PolicyReviewResponse(BaseModel):
    ticket_id: str
    policy_review: PolicyReview
    draft_response: str
    requires_supervisor: bool
    approval_type: Literal["FINAL", "EXCEPTION"]
    exception_requested: bool
    ticket_status: TicketStatus


class SupervisorDecisionResponse(BaseModel):
    ticket_id: str
    decision: Literal["APPROVE", "REJECT", "REVISE"]
    approval_state: str
    ticket_status: TicketStatus
    final_response: str | None = None
    message: str


class TicketListResponse(BaseModel):
    count: int
    tickets: list[Ticket]


class ApprovalItem(BaseModel):
    ticket_id: str
    customer_name: str
    approval_type: Literal["FINAL", "EXCEPTION"]
    exception_requested: bool
    category: str | None = None
    priority: str | None = None
    draft_response: str | None = None
    violation_count: int = 0
    updated_at: str


class PendingApprovalsResponse(BaseModel):
    count: int
    approvals: list[ApprovalItem]
