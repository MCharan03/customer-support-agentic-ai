"""Ticket lifecycle orchestration.

n8n decides *when* each step runs. This module owns the guardrails: no policy
review is skipped, no exception is auto-approved, and every transition is
persisted with an event trail.
"""

from __future__ import annotations

from typing import Literal

from a2a.client import A2AClient
from a2a.protocol import A2ATaskRequest, A2ATaskResponse
from agents.classifier.agent import classifier
from agents.policy_reviewer.agent import policy_reviewer
from database.database import Database, get_db
from errors import ServiceError
from logging_setup import stage_log
from models.schemas import (
    A2ATaskSummary,
    ClassifyResponse,
    PolicyReviewResponse,
    SpecialistResult,
    SupervisorDecisionRequest,
    SupervisorDecisionResponse,
    Ticket,
    TicketCreate,
)
from retrieval.retriever import retrieve
from services.approval_service import ApprovalService

REVIEW_LOCKED = {
    "POLICY_REVIEW",
    "SUPERVISOR_REVIEW",
    "APPROVED",
    "REJECTED",
    "RESPONDED",
    "RESOLVED",
}
FINAL_STATES = {"APPROVED", "REJECTED", "RESPONDED", "RESOLVED"}
MAX_REVISIONS = 2


class TicketService:
    def __init__(
        self,
        db: Database | None = None,
        classifier_agent=None,
        reviewer_agent=None,
    ) -> None:
        self.db = db or get_db()
        self.classifier = classifier_agent or classifier
        self.reviewer = reviewer_agent or policy_reviewer
        self.approvals = ApprovalService(self.db)

    # ------------------------------------------------------------------ tickets
    def create_ticket(self, payload: TicketCreate) -> Ticket:
        ticket_id = self.db.next_ticket_id()
        row = self.db.insert_ticket(
            ticket_id=ticket_id,
            customer_name=payload.customer_name,
            customer_email=payload.customer_email,
            query=payload.query,
        )
        stage_log("TICKET", f"{ticket_id} received")
        return Ticket.model_validate(row)

    def get_ticket(self, ticket_id: str) -> Ticket:
        row = self.db.get_ticket(ticket_id)
        if row is None:
            raise ServiceError(f"Ticket {ticket_id} not found", 404, "ticket_not_found", ticket_id)
        return Ticket.model_validate(row)

    def list_tickets(self, limit: int = 20) -> list[Ticket]:
        return [Ticket.model_validate(row) for row in self.db.list_tickets(limit)]

    # --------------------------------------------------------------- classify
    def classify(self, ticket_id: str) -> ClassifyResponse:
        ticket = self.get_ticket(ticket_id)
        if ticket.status in REVIEW_LOCKED:
            raise ServiceError(
                f"Ticket {ticket_id} is already in {ticket.status}; classification cannot be re-run.",
                409,
                "invalid_state",
                ticket_id,
            )
        if ticket.status not in {"RECEIVED", "ESCALATED"}:
            raise ServiceError(
                f"Ticket {ticket_id} is in {ticket.status}; classification was already applied.",
                409,
                "invalid_state",
                ticket_id,
            )

        result = self.classifier.classify(ticket.ticket_id, ticket.query)
        self.db.update_ticket(
            ticket_id,
            category=result.category,
            intent=result.intent,
            priority=result.priority,
            confidence=result.confidence,
            requires_specialist=result.requires_specialist,
            requires_escalation=result.requires_escalation,
            exception_requested=result.exception_requested,
            assigned_agent=result.specialist,
            status="CLASSIFIED",
        )
        self.db.add_event(
            ticket_id,
            "CLASSIFIED",
            f"category={result.category} intent={result.intent} priority={result.priority} "
            f"confidence={result.confidence:.2f}",
        )

        task: A2ATaskResponse | None = None
        if result.requires_specialist and result.specialist and result.task:
            self.db.update_ticket(ticket_id, status="ASSIGNED")
            self.db.add_event(
                ticket_id,
                "ASSIGNED",
                f"assigned to {result.specialist} for A2A task {result.task}",
            )
            self.db.update_ticket(ticket_id, status="SPECIALIST_PROCESSING")
            stage_log("A2A", f"routing to {result.specialist}")
            try:
                task = self.classifier.route_via_a2a(result, ticket.query)
            except ServiceError as exc:
                self.db.update_ticket(ticket_id, status="ESCALATED")
                self.db.add_event(
                    ticket_id, "ESCALATED", f"A2A routing failed: {exc.message}"
                )
                raise
            self.db.update_ticket(ticket_id, a2a_task_id=task.task_id)
            if task.status != "COMPLETED" or task.result is None:
                error = task.error or "specialist returned no result"
                self.db.update_ticket(ticket_id, status="ESCALATED")
                self.db.add_event(ticket_id, "ESCALATED", f"specialist failed: {error}")
                raise ServiceError(
                    f"Specialist {result.specialist} failed: {error}",
                    502,
                    "specialist_unavailable",
                    ticket_id,
                )
            self.db.update_ticket(
                ticket_id,
                specialist_response=task.result.model_dump(mode="json"),
                status="SPECIALIST_PROCESSING",
            )
            self.db.add_event(
                ticket_id,
                "SPECIALIST_PROCESSING",
                f"A2A task {task.task_id} completed with {len(task.result.evidence)} evidence chunks",
            )
        else:
            self.db.update_ticket(ticket_id, status="ESCALATED")
            self.db.add_event(
                ticket_id,
                "ESCALATED",
                "no specialist route: ticket requires human review",
            )

        summary = None
        if task is not None:
            summary = A2ATaskSummary(
                task_id=task.task_id,
                receiver=task.receiver,
                task=task.task,
                status=task.status,
                evidence_count=len(task.evidence),
                error=task.error,
            )
        refreshed = self.get_ticket(ticket_id)
        return ClassifyResponse(
            ticket_id=ticket_id,
            classification=result,
            a2a_task=summary,
            ticket_status=refreshed.status,
        )

    # ---------------------------------------------------------- policy review
    def policy_review(self, ticket_id: str) -> PolicyReviewResponse:
        ticket = self.get_ticket(ticket_id)
        if ticket.status in FINAL_STATES:
            raise ServiceError(
                f"Ticket {ticket_id} is already {ticket.status}; policy review is closed.",
                409,
                "invalid_state",
                ticket_id,
            )
        if ticket.approval_state == "PENDING":
            raise ServiceError(
                f"Ticket {ticket_id} already has a pending supervisor approval.",
                409,
                "approval_pending",
                ticket_id,
            )
        if ticket.status not in {"SPECIALIST_PROCESSING", "ESCALATED", "POLICY_REVIEW"}:
            raise ServiceError(
                f"Ticket {ticket_id} is in {ticket.status}. Run POST /classify first.",
                409,
                "invalid_state",
                ticket_id,
            )

        specialist = ticket.specialist_response
        if specialist is None:
            if ticket.assigned_agent:
                raise ServiceError(
                    f"Ticket {ticket_id} has an assigned specialist but no specialist response. "
                    "Fix the A2A failure and re-run POST /classify.",
                    409,
                    "invalid_state",
                    ticket_id,
                )
            specialist = self._escalation_draft(ticket)
            self.db.update_ticket(
                ticket_id, specialist_response=specialist.model_dump(mode="json")
            )

        self.db.update_ticket(ticket_id, status="POLICY_REVIEW")
        self.db.add_event(
            ticket_id, "POLICY_REVIEW", "checking specialist response against NovaCart policy"
        )
        stage_log("POLICY", "checking response")

        review = self.reviewer.review(
            ticket_id=ticket_id,
            query=ticket.query,
            specialist=specialist,
            exception_requested=ticket.exception_requested,
        )
        draft = (review.corrected_response or specialist.answer).strip()
        approval_type: Literal["FINAL", "EXCEPTION"] = (
            "EXCEPTION" if ticket.exception_requested else "FINAL"
        )
        self.db.update_ticket(
            ticket_id,
            policy_review=review.model_dump(mode="json"),
            draft_response=draft,
            approval_state="PENDING",
            status="SUPERVISOR_REVIEW",
        )
        self.db.add_event(
            ticket_id,
            "SUPERVISOR_REVIEW",
            f"{approval_type} approval required (compliant={review.compliant}, "
            f"violations={len(review.violations)})",
        )
        stage_log("SUPERVISOR", f"approval required ({approval_type})")

        refreshed = self.get_ticket(ticket_id)
        return PolicyReviewResponse(
            ticket_id=ticket_id,
            policy_review=review,
            draft_response=draft,
            requires_supervisor=True,
            approval_type=approval_type,
            exception_requested=ticket.exception_requested,
            ticket_status=refreshed.status,
        )

    # ----------------------------------------------------- supervisor decision
    def supervisor_decision(
        self, request: SupervisorDecisionRequest
    ) -> SupervisorDecisionResponse:
        ticket = self.get_ticket(request.ticket_id)
        if ticket.approval_state != "PENDING" or ticket.status != "SUPERVISOR_REVIEW":
            raise ServiceError(
                f"No pending approval for {ticket.ticket_id} "
                f"(approval_state={ticket.approval_state}, status={ticket.status}).",
                409,
                "no_pending_approval",
                ticket.ticket_id,
            )
        draft = (ticket.draft_response or "").strip()

        if request.decision == "APPROVE":
            final = self.approvals.build_approved_response(
                ticket, draft, request.supervisor_name, request.notes
            )
            self.db.update_ticket(
                ticket.ticket_id,
                approval_state="APPROVED",
                supervisor_name=request.supervisor_name,
                supervisor_notes=request.notes,
                final_response=final,
                status="APPROVED",
            )
            self.db.add_event(
                ticket.ticket_id,
                "APPROVED",
                f"{'exception' if ticket.exception_requested else 'final response'} approved "
                f"by {request.supervisor_name}",
            )
            stage_log("SUPERVISOR", "approved")
            return SupervisorDecisionResponse(
                ticket_id=ticket.ticket_id,
                decision="APPROVE",
                approval_state="APPROVED",
                ticket_status="APPROVED",
                final_response=final,
                message="Supervisor approved the response. Send it with POST /tickets/{id}/respond.",
            )

        if request.decision == "REJECT":
            final = self.approvals.build_rejected_response(ticket, request.supervisor_name)
            self.db.update_ticket(
                ticket.ticket_id,
                approval_state="REJECTED",
                supervisor_name=request.supervisor_name,
                supervisor_notes=request.notes,
                final_response=final,
                status="REJECTED",
            )
            self.db.add_event(
                ticket.ticket_id,
                "REJECTED",
                f"response rejected by {request.supervisor_name}",
            )
            stage_log("SUPERVISOR", "rejected")
            return SupervisorDecisionResponse(
                ticket_id=ticket.ticket_id,
                decision="REJECT",
                approval_state="REJECTED",
                ticket_status="REJECTED",
                final_response=final,
                message="Supervisor rejected the response. A policy-compliant rejection notice was prepared.",
            )

        # REVISE: supervisor sends the work back for another specialist draft.
        if not request.notes:
            raise ServiceError(
                "REVISE requires supervisor notes explaining what must change.",
                422,
                "missing_revision_notes",
                ticket.ticket_id,
            )
        revisions = sum(
            1 for event in ticket.events if event.status == "REVISION_REQUESTED"
        )
        if revisions >= MAX_REVISIONS:
            raise ServiceError(
                f"Ticket {ticket.ticket_id} already used {revisions} revisions.",
                409,
                "revision_limit",
                ticket.ticket_id,
            )
        if not ticket.assigned_agent:
            raise ServiceError(
                "Cannot revise a ticket that has no specialist assigned.",
                409,
                "invalid_state",
                ticket.ticket_id,
            )

        self.db.update_ticket(
            ticket.ticket_id,
            approval_state="REVISION_REQUESTED",
            supervisor_name=request.supervisor_name,
            supervisor_notes=request.notes,
            revision_notes=request.notes,
            status="ASSIGNED",
        )
        self.db.add_event(
            ticket.ticket_id,
            "REVISION_REQUESTED",
            f"supervisor {request.supervisor_name} requested a revision",
        )
        task = self._revise_with_specialist(ticket, request.notes)
        if task.status != "COMPLETED" or task.result is None:
            error = task.error or "specialist returned no result"
            self.db.update_ticket(ticket.ticket_id, status="ESCALATED")
            self.db.add_event(
                ticket.ticket_id, "ESCALATED", f"revision specialist failed: {error}"
            )
            raise ServiceError(
                f"Specialist revision failed: {error}", 502, "specialist_unavailable", ticket.ticket_id
            )
        self.db.update_ticket(
            ticket.ticket_id,
            a2a_task_id=task.task_id,
            specialist_response=task.result.model_dump(mode="json"),
            status="SPECIALIST_PROCESSING",
        )
        self.db.add_event(
            ticket.ticket_id,
            "SPECIALIST_PROCESSING",
            f"revised response from {ticket.assigned_agent} (A2A task {task.task_id})",
        )
        stage_log("A2A", f"revision task {task.task_id} completed")

        reviewed = self.policy_review(ticket.ticket_id)
        return SupervisorDecisionResponse(
            ticket_id=ticket.ticket_id,
            decision="REVISE",
            approval_state="PENDING",
            ticket_status=reviewed.ticket_status,
            final_response=None,
            message="Revision requested. The specialist produced a new draft and policy review ran again.",
        )

    # ------------------------------------------------------------- response
    def mark_responded(self, ticket_id: str) -> Ticket:
        ticket = self.get_ticket(ticket_id)
        if ticket.status in {"RESPONDED", "RESOLVED"}:
            return ticket
        if ticket.status not in {"APPROVED", "REJECTED"} or not ticket.final_response:
            raise ServiceError(
                f"Ticket {ticket_id} has no approved or rejected final response to send.",
                409,
                "invalid_state",
                ticket_id,
            )
        self.db.update_ticket(ticket_id, status="RESPONDED")
        self.db.add_event(ticket_id, "RESPONDED", "final response delivered to the customer")
        stage_log("TICKET", f"{ticket_id} responded")
        return self.get_ticket(ticket_id)

    def resolve(self, ticket_id: str) -> Ticket:
        ticket = self.get_ticket(ticket_id)
        if ticket.status == "RESOLVED":
            return ticket
        if ticket.status != "RESPONDED":
            raise ServiceError(
                f"Ticket {ticket_id} is {ticket.status}; only a RESPONDED ticket can be resolved.",
                409,
                "invalid_state",
                ticket_id,
            )
        self.db.update_ticket(ticket_id, status="RESOLVED")
        self.db.add_event(ticket_id, "RESOLVED", "ticket closed")
        stage_log("TICKET", f"{ticket_id} resolved")
        return self.get_ticket(ticket_id)

    # ------------------------------------------------------------- internals
    def _revise_with_specialist(
        self, ticket: Ticket, notes: str
    ) -> A2ATaskResponse:
        message = A2ATaskRequest(
            sender="supervisor-review",
            receiver=str(ticket.assigned_agent),
            task="revise_response",
            ticket_id=ticket.ticket_id,
            payload={
                "intent": ticket.intent or "revision",
                "query": ticket.query,
                "category": ticket.category or "UNKNOWN",
                "priority": ticket.priority or "MEDIUM",
                "revision_notes": notes,
            },
        )
        return A2AClient().send_task(message)

    def _escalation_draft(self, ticket: Ticket) -> SpecialistResult:
        evidence = retrieve(ticket.query, top_k=4, topics=["escalation"])
        return SpecialistResult(
            answer=(
                "NovaCart support could not find an answer to this request in its manuals, "
                "FAQs, or policies. The assistant will not guess or share personal contact "
                "details. This ticket needs human review, and a NovaCart supervisor will "
                "decide the next step."
            ),
            evidence=evidence,
            confidence=0.2,
            requires_escalation=True,
            insufficient_evidence=True,
        )


ticket_service = TicketService()
