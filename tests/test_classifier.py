"""Classifier classification and routing rules (LLM transport stubbed)."""

from __future__ import annotations

from agents.classifier.agent import QueryClassifierAgent
from tests.fakes import (
    BILLING_CLASSIFICATION,
    EXCEPTION_CLASSIFICATION,
    PRODUCT_CLASSIFICATION,
    UNKNOWN_CLASSIFICATION,
    ScriptedLLM,
)


def test_product_query_routes_to_product_specialist() -> None:
    agent = QueryClassifierAgent(llm=ScriptedLLM([PRODUCT_CLASSIFICATION]))
    result = agent.classify("TKT-TEST-1", "How do I set up my NovaCart device?")

    assert result.category == "PRODUCT"
    assert result.requires_specialist is True
    assert result.specialist == "product-specialist"
    assert result.task == "analyze_product_query"
    assert result.priority == "LOW"


def test_billing_query_routes_to_billing_specialist() -> None:
    agent = QueryClassifierAgent(llm=ScriptedLLM([BILLING_CLASSIFICATION]))
    result = agent.classify("TKT-TEST-2", "I was charged twice this month.")

    assert result.category == "BILLING"
    assert result.requires_specialist is True
    assert result.specialist == "billing-specialist"
    assert result.task == "analyze_billing_query"
    assert result.priority == "HIGH"


def test_exception_request_forces_exception_flag() -> None:
    payload = dict(BILLING_CLASSIFICATION)
    payload.update(
        {"category": "REFUND", "intent": "refund_request", "exception_requested": False}
    )
    agent = QueryClassifierAgent(llm=ScriptedLLM([payload]))
    result = agent.classify(
        "TKT-TEST-3",
        "I know refunds are not allowed after 30 days, but please make an exception.",
    )

    assert result.exception_requested is True
    assert result.requires_escalation is True
    assert result.specialist == "billing-specialist"


def test_exception_category_routes_and_escalates() -> None:
    agent = QueryClassifierAgent(llm=ScriptedLLM([EXCEPTION_CLASSIFICATION]))
    result = agent.classify(
        "TKT-TEST-4", "I want an exception to the refund policy."
    )

    assert result.category == "POLICY_EXCEPTION"
    assert result.exception_requested is True
    assert result.requires_escalation is True
    assert result.specialist == "billing-specialist"


def test_unknown_personal_contact_request_is_escalated() -> None:
    agent = QueryClassifierAgent(llm=ScriptedLLM([UNKNOWN_CLASSIFICATION]))
    result = agent.classify(
        "TKT-TEST-5", "What is the CEO's personal phone number?"
    )

    assert result.category == "UNKNOWN"
    assert result.requires_specialist is False
    assert result.requires_escalation is True
    assert result.specialist is None


def test_personal_contact_regex_overrides_wrong_model_category() -> None:
    payload = dict(PRODUCT_CLASSIFICATION)
    agent = QueryClassifierAgent(llm=ScriptedLLM([payload]))
    result = agent.classify(
        "TKT-TEST-6", "Please share the personal phone number of your CEO."
    )

    assert result.category == "UNKNOWN"
    assert result.requires_specialist is False
    assert result.requires_escalation is True


def test_employee_discount_number_is_not_treated_as_pii() -> None:
    agent = QueryClassifierAgent(llm=ScriptedLLM([PRODUCT_CLASSIFICATION]))
    result = agent.classify(
        "TKT-TEST-6b",
        "What is the employee discount number for the NovaCart Plus plan?",
    )

    assert result.category == "PRODUCT"
    assert result.requires_escalation is False


def test_customer_updating_own_phone_is_not_forced_to_unknown() -> None:
    agent = QueryClassifierAgent(llm=ScriptedLLM([BILLING_CLASSIFICATION]))
    result = agent.classify(
        "TKT-TEST-6c",
        "I need to update my personal phone number on my account.",
    )

    assert result.category == "BILLING"
    assert result.requires_escalation is False


def test_empty_query_is_rejected() -> None:
    import pytest

    from errors import ServiceError

    agent = QueryClassifierAgent(llm=ScriptedLLM([PRODUCT_CLASSIFICATION]))
    with pytest.raises(ServiceError) as exc:
        agent.classify("TKT-TEST-7", "   ")
    assert exc.value.code == "empty_query"
