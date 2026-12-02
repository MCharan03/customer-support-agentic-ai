"""FastAPI service for the NovaCart customer support system.

Endpoints are thin: they call the ticket service, which calls the classifier,
the A2A specialist transport, and the policy reviewer. The A2A router is
mounted here, so specialist tasks travel over real HTTP on this port.
"""

from __future__ import annotations

import hmac
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, Header, Request
from fastapi.responses import FileResponse, JSONResponse

from a2a.server import register_builtin_agents
from a2a.server import router as a2a_router
from config import get_settings
from database.database import get_db
from errors import ServiceError
from logging_setup import setup_logging, stage_log
from models.schemas import (
    ClassifyRequest,
    ClassifyResponse,
    ErrorBody,
    HealthResponse,
    IngestResponse,
    PendingApprovalsResponse,
    PolicyReviewRequest,
    PolicyReviewResponse,
    SupervisorDecisionRequest,
    SupervisorDecisionResponse,
    Ticket,
    TicketCreate,
    TicketListResponse,
)
from retrieval.ingest import ensure_knowledge, ingest_knowledge
from retrieval.retriever import retrieve
from retrieval.vector_store import get_store
from services.approval_service import approval_service
from services.ticket_service import ticket_service

setup_logging()
register_builtin_agents()

app = FastAPI(
    title="NovaCart Customer Support API",
    version="1.0.0",
    description=(
        "Agentic customer support for the fictional company NovaCart: query "
        "classification, HTTP/JSON A2A specialist routing, RAG evidence, policy "
        "review, and supervisor approval. n8n drives the workflow order."
    ),
    openapi_tags=[
        {"name": "system", "description": "Health and readiness"},
        {"name": "tickets", "description": "Ticket intake and lifecycle"},
        {"name": "agents", "description": "Classification and policy review"},
        {"name": "a2a", "description": "Agent-to-agent tasks over HTTP/JSON"},
        {"name": "supervisor", "description": "Human-in-the-loop approval"},
        {"name": "knowledge", "description": "Vector knowledge base"},
    ],
)

app.include_router(a2a_router)

_UI_FILE = Path(__file__).resolve().parent / "ui" / "index.html"


def require_supervisor_token(
    x_supervisor_token: str | None = Header(default=None),
) -> None:
    """Optional access code for supervisor actions.

    An empty ``SUPERVISOR_TOKEN`` keeps the local demo open. When it is set,
    every supervisor endpoint requires the matching ``X-Supervisor-Token``
    header, so approval is not available to anyone who can reach the port.
    """
    expected = get_settings().supervisor_token
    if expected and not hmac.compare_digest(x_supervisor_token or "", expected):
        raise ServiceError(
            "Supervisor access code is missing or invalid.", 401, "supervisor_unauthorized"
        )


@app.get("/", include_in_schema=False)
def support_console() -> FileResponse:
    """Interactive browser console for the whole support workflow."""
    return FileResponse(_UI_FILE, media_type="text/html")


@app.get("/ui", include_in_schema=False)
def support_console_alias() -> FileResponse:
    return FileResponse(_UI_FILE, media_type="text/html")


@app.exception_handler(ServiceError)
async def service_error_handler(request: Request, exc: ServiceError) -> JSONResponse:
    stage_log("APP", f"{exc.code}: {exc.message}", level=40)
    body = ErrorBody(error=exc.code, detail=exc.message, ticket_id=exc.ticket_id)
    return JSONResponse(status_code=exc.status_code, content=body.model_dump())


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    stage_log("APP", f"unhandled {type(exc).__name__}: {exc}", level=40)
    body = ErrorBody(
        error="internal_error",
        detail=f"{type(exc).__name__}: {exc}",
    )
    return JSONResponse(status_code=500, content=body.model_dump())


def _ollama_status() -> str:
    settings = get_settings()
    url = settings.ollama_base_url.rstrip("/")
    try:
        response = httpx.get(f"{url}/api/tags", timeout=3.0)
    except httpx.HTTPError:
        return "unavailable"
    if response.status_code >= 400:
        return f"http_{response.status_code}"
    try:
        names = [model.get("name", "") for model in response.json().get("models", [])]
    except ValueError:
        return "invalid_response"
    model = settings.ollama_model
    if (
        model in names
        or f"{model}:latest" in names
        or any(name.split(":")[0] == model for name in names)
    ):
        return "ok"
    return f"model_missing:{model}"


def _n8n_status() -> str:
    settings = get_settings()
    if not settings.n8n_base_url:
        return "not_configured"
    try:
        response = httpx.get(
            f"{settings.n8n_base_url.rstrip('/')}/healthz", timeout=2.0
        )
    except httpx.HTTPError:
        return "unavailable"
    return "ok" if response.status_code < 400 else f"http_{response.status_code}"


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health() -> HealthResponse:
    ollama = _ollama_status()
    try:
        get_db().list_tickets(limit=1)
        database = "ok"
    except Exception as exc:  # noqa: BLE001 - health must report, not crash
        database = f"error: {exc}"
    try:
        chunks = get_store().count()
        chroma = "ok" if chunks > 0 else "empty"
    except Exception as exc:  # noqa: BLE001 - health must report, not crash
        chunks = 0
        chroma = f"error: {exc}"
    n8n = _n8n_status()
    ready = ollama == "ok" and database == "ok" and chunks > 0
    return HealthResponse(
        status="ok" if ready else "degraded",
        ready=ready,
        ollama=ollama,
        ollama_model=get_settings().ollama_model,
        database=database,
        chroma=chroma,
        knowledge_chunks=chunks,
        n8n=n8n,
        detail=None
        if ready
        else "Not ready. Check Ollama, run the knowledge ingest, and check the database.",
        supervisor_auth="token" if get_settings().supervisor_token else "open",
    )


@app.post("/tickets", response_model=Ticket, status_code=201, tags=["tickets"])
def create_ticket(payload: TicketCreate) -> Ticket:
    return ticket_service.create_ticket(payload)


@app.get("/tickets", response_model=TicketListResponse, tags=["tickets"])
def list_tickets(limit: int = 20) -> TicketListResponse:
    tickets = ticket_service.list_tickets(limit=max(1, min(limit, 200)))
    return TicketListResponse(count=len(tickets), tickets=tickets)


@app.get("/tickets/{ticket_id}", response_model=Ticket, tags=["tickets"])
def get_ticket(ticket_id: str) -> Ticket:
    return ticket_service.get_ticket(ticket_id)


@app.post("/classify", response_model=ClassifyResponse, tags=["agents"])
def classify(payload: ClassifyRequest) -> ClassifyResponse:
    return ticket_service.classify(payload.ticket_id)


@app.post("/policy/review", response_model=PolicyReviewResponse, tags=["agents"])
def policy_review(payload: PolicyReviewRequest) -> PolicyReviewResponse:
    return ticket_service.policy_review(payload.ticket_id)


@app.post(
    "/supervisor/decision",
    response_model=SupervisorDecisionResponse,
    tags=["supervisor"],
    dependencies=[Depends(require_supervisor_token)],
)
def supervisor_decision(
    payload: SupervisorDecisionRequest,
) -> SupervisorDecisionResponse:
    return ticket_service.supervisor_decision(payload)


@app.get(
    "/approvals/pending",
    response_model=PendingApprovalsResponse,
    tags=["supervisor"],
    dependencies=[Depends(require_supervisor_token)],
)
def pending_approvals() -> PendingApprovalsResponse:
    return approval_service.pending()


@app.post(
    "/tickets/{ticket_id}/respond",
    response_model=Ticket,
    tags=["tickets"],
    dependencies=[Depends(require_supervisor_token)],
)
def respond(ticket_id: str) -> Ticket:
    return ticket_service.mark_responded(ticket_id)


@app.post(
    "/tickets/{ticket_id}/resolve",
    response_model=Ticket,
    tags=["tickets"],
    dependencies=[Depends(require_supervisor_token)],
)
def resolve(ticket_id: str) -> Ticket:
    return ticket_service.resolve(ticket_id)


@app.post("/knowledge/rebuild", response_model=IngestResponse, tags=["knowledge"])
def rebuild_knowledge() -> IngestResponse:
    return IngestResponse(**ingest_knowledge(rebuild=True))


@app.post("/knowledge/ensure", response_model=IngestResponse, tags=["knowledge"])
def ensure_knowledge_index() -> IngestResponse:
    result = ensure_knowledge()
    return IngestResponse(
        documents=result["documents"] or 0,
        chunks=result["chunks"],
        collection=result["collection"],
        embedding_provider=result["embedding_provider"],
    )


@app.get("/knowledge/search", tags=["knowledge"])
def knowledge_search(q: str, top_k: int = 4) -> dict:
    """Inspect retrieval directly; useful when demonstrating RAG during a viva."""
    if not q.strip():
        raise ServiceError("Query parameter q is required", 422, "empty_query")
    limit = max(1, min(top_k, 10))
    evidence = retrieve(q, top_k=limit)
    return {"query": q, "count": len(evidence), "evidence": [item.model_dump() for item in evidence]}
