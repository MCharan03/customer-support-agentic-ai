"""Approval text must stop describing a pending review once a decision exists."""

from __future__ import annotations

from services.approval_service import _strip_pending_review


def test_removes_supervisor_review_sentence() -> None:
    text = (
        "We will investigate within 2 business days. "
        "A human supervisor will review your case and make a decision."
    )
    cleaned = _strip_pending_review(text)

    assert "2 business days" in cleaned
    assert "supervisor" not in cleaned.lower()


def test_removes_pending_supervisor_sentence() -> None:
    text = (
        "Your request asks for an exception. This ticket has been sent for "
        "supervisor review and no outcome is confirmed yet."
    )
    cleaned = _strip_pending_review(text)

    assert "sent for supervisor review" not in cleaned.lower()
    assert "no outcome is confirmed" not in cleaned.lower()


def test_keeps_a_real_billing_investigation_sentence() -> None:
    text = "The refund is pending review by our billing team."
    assert _strip_pending_review(text) == text
