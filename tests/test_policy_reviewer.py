"""Policy Reviewer: violations are detected and corrected, clean drafts pass."""

from __future__ import annotations

from agents.policy_reviewer.agent import PolicyReviewerAgent, detect_violations
from models.schemas import Evidence, SpecialistResult
from retrieval.retriever import retrieve
from tests.fakes import POLICY_MODEL_CORRECTS, POLICY_MODEL_SAYS_COMPLIANT, ScriptedLLM

POLICY_QUERY = "duplicate charge refund policy 5 to 7 business days 30 days supervisor"


def _evidence() -> list[Evidence]:
    items = retrieve(POLICY_QUERY, top_k=4, topics=["billing", "refund"])
    assert items, "expected NovaCart evidence"
    return items


def _specialist(answer: str, evidence: list[Evidence] | None = None) -> SpecialistResult:
    return SpecialistResult(
        answer=answer,
        evidence=evidence if evidence is not None else _evidence(),
        confidence=0.9,
        requires_escalation=False,
    )


def test_unsupported_refund_promise_is_corrected() -> None:
    reviewer = PolicyReviewerAgent(llm=ScriptedLLM([POLICY_MODEL_SAYS_COMPLIANT]))
    review = reviewer.review(
        ticket_id="TKT-TEST-3",
        query="I was charged twice and want my refund.",
        specialist=_specialist("Your refund will definitely arrive tomorrow."),
    )

    assert review.compliant is False
    assert any(
        violation.type == "UNSUPPORTED_PROMISE" for violation in review.violations
    )
    assert "tomorrow" not in review.corrected_response.lower()
    assert review.corrected_response.strip()


def test_model_correction_is_kept_when_it_is_safe() -> None:
    reviewer = PolicyReviewerAgent(llm=ScriptedLLM([POLICY_MODEL_CORRECTS]))
    review = reviewer.review(
        ticket_id="TKT-TEST-3b",
        query="I was charged twice and want my refund.",
        specialist=_specialist("Your refund will definitely arrive tomorrow."),
    )

    assert review.compliant is False
    assert review.corrected_response == (
        "We will review the duplicate charge under the NovaCart billing policy."
    )


def test_compliant_response_passes_without_correction() -> None:
    reviewer = PolicyReviewerAgent(llm=ScriptedLLM([POLICY_MODEL_SAYS_COMPLIANT]))
    answer = (
        "NovaCart investigates a reported duplicate charge within 2 business days. "
        "If the duplicate is confirmed, the extra charge is refunded, and the refund "
        "is submitted within 5 to 7 business days."
    )
    review = reviewer.review(
        ticket_id="TKT-TEST-8",
        query="I was charged twice this month.",
        specialist=_specialist(answer),
    )

    assert review.compliant is True
    assert review.violations == []
    assert review.corrected_response == answer
    assert review.evidence


def test_exception_request_requires_supervisor() -> None:
    reviewer = PolicyReviewerAgent(llm=ScriptedLLM([POLICY_MODEL_SAYS_COMPLIANT]))
    review = reviewer.review(
        ticket_id="TKT-TEST-4",
        query="I know refunds are not allowed after 30 days, but please make an exception.",
        specialist=_specialist(
            "Standard refunds are available within 30 days of the original charge.",
            evidence=_evidence(),
        ),
        exception_requested=True,
    )

    assert review.exception_requested is True
    assert review.requires_supervisor is True


def test_missing_evidence_is_a_violation() -> None:
    reviewer = PolicyReviewerAgent(llm=ScriptedLLM([POLICY_MODEL_SAYS_COMPLIANT]))
    review = reviewer.review(
        ticket_id="TKT-TEST-9",
        query="Is there a loyalty discount?",
        specialist=SpecialistResult(
            answer="Yes, NovaCart always gives a 50 percent loyalty discount.",
            evidence=[],
            confidence=0.3,
            requires_escalation=False,
        ),
    )

    assert review.compliant is False
    assert any(violation.type == "MISSING_EVIDENCE" for violation in review.violations)


def test_unsafe_model_correction_is_not_accepted() -> None:
    unsafe = dict(POLICY_MODEL_SAYS_COMPLIANT)
    unsafe["corrected_response"] = "Your refund will definitely arrive tomorrow."
    reviewer = PolicyReviewerAgent(llm=ScriptedLLM([unsafe]))
    review = reviewer.review(
        ticket_id="TKT-TEST-10",
        query="I was charged twice and want my refund.",
        specialist=_specialist(
            "NovaCart investigates duplicate charges within 2 business days."
        ),
    )

    assert review.compliant is False
    assert any(
        violation.type == "UNSUPPORTED_PROMISE" for violation in review.violations
    )
    assert "tomorrow" not in review.corrected_response.lower()


def test_credential_warning_is_not_flagged() -> None:
    assert detect_violations(
        "Please do not share your card number or CVV with anyone."
    ) == []


def test_detect_violations_ignores_negated_policy_quotes() -> None:
    safe = (
        'NovaCart refund policy, section 4.1, states: "A refund arriving tomorrow, '
        'the same day, or within 24 hours is not a NovaCart commitment."'
    )
    assert detect_violations(safe) == []


def test_unauthorized_approval_claim_is_flagged() -> None:
    violations = detect_violations("I have approved your exception and the refund is granted.")
    assert any(item.type == "UNAUTHORIZED_EXCEPTION" for item in violations)
