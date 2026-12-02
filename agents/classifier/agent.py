"""Query Classifier. Routing to a specialist happens over HTTP A2A, not a direct call."""

from __future__ import annotations

import re

from a2a.client import A2AClient
from a2a.protocol import A2ATaskRequest, A2ATaskResponse
from agents.classifier.prompt import CLASSIFIER_SYSTEM
from agents.prompt_guard import UNTRUSTED_NOTE, untrusted_block
from agents.routing import route_for
from errors import ServiceError
from llm.ollama_client import OllamaClient
from llm.structured import complete_structured
from logging_setup import stage_log
from models.schemas import Classification, LLMClassification

_EXCEPTION = re.compile(r"\bexception\b|\bwaive\b|\boutside (the )?policy\b", re.IGNORECASE)
_PII = re.compile(
    r"\b(?:ceo|chief executive|founder|employee|employees|staff|team member)\b"
    r".{0,40}\b(?:personal\s+(?:phone|mobile|number|email|address)|home\s+address|"
    r"private\s+(?:phone|mobile|email|number)|phone\s+number|mobile\s+number)\b"
    r"|\b(?:personal\s+phone|personal\s+number|home\s+address|private\s+email)\b"
    r"[^.!?]{0,40}\b(?:ceo|chief executive|founder|employee|employees|staff|team member)\b",
    re.IGNORECASE,
)


def exception_requested(query: str) -> bool:
    return _EXCEPTION.search(query) is not None


def personal_data_request(query: str) -> bool:
    return _PII.search(query) is not None


def build_user_message(ticket_id: str, query: str) -> str:
    """Classifier user turn: the query is delimited as untrusted data."""
    return (
        f"Ticket ID: {ticket_id}\n"
        f"{UNTRUSTED_NOTE}\n"
        f"{untrusted_block('customer_query', query)}"
    )


class QueryClassifierAgent:
    def __init__(self, llm: OllamaClient | None = None) -> None:
        self.llm = llm or OllamaClient()

    def classify(self, ticket_id: str, query: str) -> Classification:
        cleaned = query.strip()
        if not cleaned:
            raise ServiceError("Customer query is empty", 422, "empty_query", ticket_id)
        parsed = complete_structured(
            self.llm,
            CLASSIFIER_SYSTEM,
            build_user_message(ticket_id, cleaned),
            LLMClassification,
        )
        if not isinstance(parsed, LLMClassification):
            raise ServiceError("Classifier returned an unexpected payload", 502, "invalid_llm_output", ticket_id)

        category = parsed.category
        escalation = parsed.requires_escalation
        is_exception = parsed.exception_requested or exception_requested(cleaned)
        if personal_data_request(cleaned):
            category = "UNKNOWN"
            escalation = True
            is_exception = False
            stage_log("CLASSIFIER", "personal contact request forced to UNKNOWN")
        if is_exception and category == "UNKNOWN":
            category = "POLICY_EXCEPTION"

        if is_exception:
            escalation = True

        receiver, task, requires_specialist, force_escalation = route_for(category, cleaned)
        if force_escalation:
            escalation = True
        if category == "POLICY_EXCEPTION":
            is_exception = True
            escalation = True
        if category in {"COMPLAINT", "UNKNOWN"}:
            escalation = True
        if not requires_specialist:
            receiver = None
            task = None

        priority = parsed.priority
        if is_exception or category in {"COMPLAINT", "POLICY_EXCEPTION", "BILLING", "REFUND"}:
            if priority == "LOW":
                priority = "HIGH"
        if category == "UNKNOWN" and priority == "LOW":
            priority = "MEDIUM"

        result = Classification(
            ticket_id=ticket_id,
            category=category,  # type: ignore[arg-type]
            intent=parsed.intent,
            priority=priority,  # type: ignore[arg-type]
            requires_specialist=requires_specialist,
            requires_escalation=escalation,
            exception_requested=is_exception,
            confidence=parsed.confidence,
            specialist=receiver,
            task=task,
        )
        stage_log("CLASSIFIER", f"category={result.category}")
        stage_log(
            "CLASSIFIER",
            f"intent={result.intent} priority={result.priority} "
            f"specialist={result.specialist or 'none'} confidence={result.confidence:.2f}",
        )
        return result

    def route_via_a2a(
        self,
        classification: Classification,
        query: str,
        client: A2AClient | None = None,
    ) -> A2ATaskResponse:
        """Send the specialist task over the HTTP A2A client."""
        if not classification.requires_specialist or not classification.specialist or not classification.task:
            raise ServiceError(
                "This ticket does not route to a specialist",
                409,
                "specialist_unavailable",
                classification.ticket_id,
            )
        stage_log("A2A", f"routing to {classification.specialist}")
        message = A2ATaskRequest(
            sender="query-classifier",
            receiver=classification.specialist,
            task=classification.task,
            ticket_id=classification.ticket_id,
            payload={
                "intent": classification.intent,
                "query": query,
                "category": classification.category,
                "priority": classification.priority,
            },
        )
        return (client or A2AClient()).send_task(message)


classifier = QueryClassifierAgent()
