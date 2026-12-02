"""Ticket and approval orchestration used by the FastAPI layer.

n8n drives the order of these operations; this module owns the state
transitions and never skips policy review or supervisor approval.
"""

from __future__ import annotations

import re

from logging_setup import stage_log
from models.schemas import ApprovalItem, PendingApprovalsResponse, Ticket
from database.database import Database, get_db

_PENDING_REVIEW = re.compile(
    r"\b(?:will|shall|is being|has been sent|sent for|awaiting|pending)\b[^.!?]{0,60}"
    r"\b(?:supervisor|human|manager)\b[^.!?]{0,30}"
    r"\b(?:review|decision|approval|approve)\b"
    r"|\b(?:supervisor|human|manager)\b[^.!?]{0,40}"
    r"\b(?:will|shall|is being|has been sent)\b[^.!?]{0,30}"
    r"\b(?:review|decide|decision|approve|approval)\b"
    r"|\bno outcome is confirmed\b",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def _strip_pending_review(text: str) -> str:
    """Drop "a supervisor will review this" sentences once a decision exists."""
    sentences = [item.strip() for item in _SENTENCE_SPLIT.split(text) if item.strip()]
    return " ".join(
        item for item in sentences if not _PENDING_REVIEW.search(item)
    ).strip()


class ApprovalService:
    """Builds customer-facing text from recorded human decisions."""

    def __init__(self, db: Database | None = None) -> None:
        self.db = db or get_db()

    def build_approved_response(
        self,
        ticket: Ticket,
        draft: str,
        supervisor_name: str,
        notes: str | None,
    ) -> str:
        body = _strip_pending_review(draft.strip()) or (
            "Your request has been reviewed by NovaCart support."
        )
        if ticket.exception_requested:
            parts = [
                f"NovaCart supervisor {supervisor_name} approved an exception for this ticket.",
                body,
            ]
            if notes:
                parts.append(f"Supervisor note: {notes}")
            stage_log("SUPERVISOR", f"exception approved by {supervisor_name}")
            return "\n\n".join(parts)
        stage_log("SUPERVISOR", f"final response approved by {supervisor_name}")
        return body

    def build_rejected_response(self, ticket: Ticket, supervisor_name: str) -> str:
        if ticket.exception_requested:
            stage_log("SUPERVISOR", f"exception rejected by {supervisor_name}")
            return (
                f"NovaCart supervisor {supervisor_name} reviewed your request for an exception "
                "and did not approve it. Standard NovaCart policy still applies, so the outcome "
                "described in the policy is unchanged. If you would like this reviewed again, "
                "reply to this ticket and a human agent will follow up."
            )
        stage_log("SUPERVISOR", f"final response rejected by {supervisor_name}")
        return (
            f"Your NovaCart ticket was reviewed by supervisor {supervisor_name}, who did not "
            "approve the proposed response. A human NovaCart support agent will follow up with "
            "you directly."
        )

    def pending(self) -> PendingApprovalsResponse:
        approvals: list[ApprovalItem] = []
        for row in self.db.list_pending_approvals():
            review = row.get("policy_review") or {}
            approvals.append(
                ApprovalItem(
                    ticket_id=row["ticket_id"],
                    customer_name=row["customer_name"],
                    approval_type="EXCEPTION" if row.get("exception_requested") else "FINAL",
                    exception_requested=bool(row.get("exception_requested")),
                    category=row.get("category"),
                    priority=row.get("priority"),
                    draft_response=row.get("draft_response"),
                    violation_count=len(review.get("violations") or []),
                    updated_at=row["updated_at"],
                )
            )
        return PendingApprovalsResponse(count=len(approvals), approvals=approvals)


approval_service = ApprovalService()
