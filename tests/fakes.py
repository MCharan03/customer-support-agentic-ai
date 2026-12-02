"""Deterministic test doubles.

The production code always calls Ollama. Tests replace the LLM transport with a
scripted client so workflow, routing, and guardrail assertions are repeatable
without pretending the model answered.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from a2a.server import get_registration, register_agent
from models.schemas import Evidence, SpecialistResult

PRODUCT_CLASSIFICATION = {
    "category": "PRODUCT",
    "intent": "device_setup",
    "priority": "LOW",
    "requires_specialist": True,
    "requires_escalation": False,
    "exception_requested": False,
    "confidence": 0.93,
}

BILLING_CLASSIFICATION = {
    "category": "BILLING",
    "intent": "duplicate_charge",
    "priority": "HIGH",
    "requires_specialist": True,
    "requires_escalation": False,
    "exception_requested": False,
    "confidence": 0.95,
}

EXCEPTION_CLASSIFICATION = {
    "category": "POLICY_EXCEPTION",
    "intent": "refund_exception",
    "priority": "HIGH",
    "requires_specialist": True,
    "requires_escalation": True,
    "exception_requested": True,
    "confidence": 0.96,
}

UNKNOWN_CLASSIFICATION = {
    "category": "UNKNOWN",
    "intent": "personal_contact",
    "priority": "HIGH",
    "requires_specialist": False,
    "requires_escalation": True,
    "exception_requested": False,
    "confidence": 0.97,
}

POLICY_MODEL_SAYS_COMPLIANT = {
    "compliant": True,
    "violations": [],
    "corrected_response": "",
    "requires_supervisor": False,
    "exception_requested": False,
    "notes": "Looks fine.",
}

POLICY_MODEL_CORRECTS = {
    "compliant": False,
    "violations": [
        {
            "type": "UNSUPPORTED_PROMISE",
            "description": "Specialist promised a next-day refund.",
        }
    ],
    "corrected_response": "We will review the duplicate charge under the NovaCart billing policy.",
    "requires_supervisor": True,
    "exception_requested": False,
    "notes": "Removed the promise.",
}


class ScriptedLLM:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.responses = list(responses)
        self.calls: list[str] = []

    def chat_json(self, system: str, user: str) -> dict[str, Any]:
        self.calls.append(user)
        if not self.responses:
            raise AssertionError("ScriptedLLM has no scripted response left")
        return self.responses.pop(0)


def make_billing_stub(
    answer: str = "Your refund will definitely arrive tomorrow.",
    evidence: list[Evidence] | None = None,
):
    def handler(message) -> SpecialistResult:
        from retrieval.retriever import retrieve_with_fallback

        chosen = evidence
        if chosen is None:
            chosen = retrieve_with_fallback(
                str(message.payload.get("query", "")), ["billing", "refund"]
            )
        return SpecialistResult(
            answer=answer,
            evidence=chosen,
            confidence=0.9,
            requires_escalation=False,
        )

    return handler


@contextmanager
def runtime_stubs(
    classifier_responses: list[dict[str, Any]],
    reviewer_responses: list[dict[str, Any]],
    billing_answer: str = "Your refund will definitely arrive tomorrow.",
) -> Iterator[None]:
    """Swap the LLMs used by the running API and stub the billing A2A agent."""
    from agents.classifier.agent import classifier
    from agents.policy_reviewer.agent import policy_reviewer

    registration = get_registration("billing-specialist")
    assert registration is not None and registration.handler is not None
    original_classifier_llm = classifier.llm
    original_reviewer_llm = policy_reviewer.llm

    classifier.llm = ScriptedLLM(classifier_responses)
    policy_reviewer.llm = ScriptedLLM(reviewer_responses)
    register_agent(
        "billing-specialist",
        make_billing_stub(billing_answer),
        description=registration.description,
        tasks=registration.tasks,
    )
    try:
        yield
    finally:
        classifier.llm = original_classifier_llm
        policy_reviewer.llm = original_reviewer_llm
        register_agent(
            "billing-specialist",
            registration.handler,
            description=registration.description,
            tasks=registration.tasks,
        )
