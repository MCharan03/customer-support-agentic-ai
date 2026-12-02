"""The evaluation harness itself must produce correct, repeatable metrics."""

from __future__ import annotations

from evaluation.run_eval import (
    evaluate_classifier_cases,
    evaluate_rag_cases,
    load_cases,
)
from errors import ServiceError
from models.schemas import Classification, Evidence


class FakeClassifier:
    def classify(self, ticket_id: str, query: str) -> Classification:
        if not query.strip():
            raise ServiceError("Customer query is empty", 422, "empty_query", ticket_id)
        return Classification(
            ticket_id=ticket_id,
            category="BILLING",
            intent="duplicate_charge",
            priority="HIGH",
            requires_specialist=True,
            requires_escalation=False,
            exception_requested=False,
            confidence=0.9,
            specialist="billing-specialist",
            task="analyze_billing_query",
        )


def test_classifier_metrics_and_error_cases() -> None:
    cases = [
        {
            "id": "T-01",
            "query": "I was charged twice.",
            "expected_category": "BILLING",
            "expected_specialist": "billing-specialist",
            "expected_exception": False,
            "expected_escalation": False,
        },
        {"id": "T-02", "query": "   ", "expected_error": "empty_query"},
    ]
    report = evaluate_classifier_cases(cases, FakeClassifier())

    assert report["total"] == 2
    assert report["passed"] == 2
    assert report["category_accuracy"] == 1.0
    assert report["routing_accuracy"] == 1.0
    assert report["exception_accuracy"] == 1.0
    assert report["escalation_accuracy"] == 1.0


def test_rag_metrics_hit_and_miss() -> None:
    evidence = [
        Evidence(
            source="refund_policy.md",
            section="4.1",
            text="Approved refunds are submitted within 5 to 7 business days.",
            score=0.9,
        ),
        Evidence(
            source="billing_policy.md",
            section="3.2",
            text="NovaCart investigates duplicate charges within 2 business days.",
            score=0.8,
        ),
    ]

    def fake_retrieve(query: str, top_k: int = 4) -> list[Evidence]:
        return evidence[:top_k]

    cases = [
        {
            "id": "R-01",
            "query": "refund timeline",
            "expected_sources": ["refund_policy.md"],
            "expected_keywords": ["5 to 7 business days"],
        },
        {
            "id": "R-02",
            "query": "cancellation",
            "expected_sources": ["cancellation_policy.md"],
            "expected_keywords": ["48 hours"],
        },
    ]
    report = evaluate_rag_cases(cases, fake_retrieve, top_k=2)

    assert report["total"] == 2
    assert report["source_hits"] == 1
    assert report["source_hit_rate"] == 0.5
    assert report["keyword_hits"] == 1
    assert report["keyword_accuracy"] == 0.5
    assert report["mrr"] == 0.5
    assert [case["pass"] for case in report["cases"]] == [True, False]


def test_shipped_datasets_load() -> None:
    classifier_cases = load_cases("classifier_cases.json")
    rag_cases = load_cases("rag_cases.json")

    assert len(classifier_cases) >= 10
    assert len(rag_cases) >= 8
    assert any(case.get("expected_error") for case in classifier_cases)
    assert all(case.get("expected_sources") for case in rag_cases)
