"""API and ticket lifecycle tests against a live FastAPI server."""

from __future__ import annotations

import httpx

from tests.fakes import (
    BILLING_CLASSIFICATION,
    EXCEPTION_CLASSIFICATION,
    POLICY_MODEL_SAYS_COMPLIANT,
    UNKNOWN_CLASSIFICATION,
    runtime_stubs,
)

EXCEPTION_QUERY = (
    "I know refunds are not allowed after 30 days, but please make an exception."
)


def _post(api: str, path: str, payload: dict | None = None, timeout: float = 120) -> httpx.Response:
    return httpx.post(f"{api}{path}", json=payload, timeout=timeout)


def _get(api: str, path: str, timeout: float = 30) -> httpx.Response:
    return httpx.get(f"{api}{path}", timeout=timeout)


def _create_ticket(api: str, query: str, name: str = "Rahul") -> dict:
    response = _post(api, "/tickets", {"customer_name": name, "query": query})
    assert response.status_code == 201, response.text
    return response.json()


def test_support_console_is_served(live_api: str) -> None:
    response = _get(live_api, "/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "NovaCart" in response.text
    assert 'id="ticket-view"' in response.text
    assert "data-decision" in response.text

    alias = _get(live_api, "/ui")
    assert alias.status_code == 200
    assert alias.text == response.text


def test_health_reports_ready_components(live_api: str) -> None:
    response = _get(live_api, "/health", timeout=30)
    assert response.status_code == 200
    body = response.json()
    assert body["database"] == "ok"
    assert body["knowledge_chunks"] > 0
    assert body["chroma"] == "ok"
    assert isinstance(body["ready"], bool)


def test_ticket_intake_and_validation(live_api: str) -> None:
    ticket = _create_ticket(live_api, "How do I set up my NovaCart device?", "Product User")
    assert ticket["ticket_id"].startswith("TKT-")
    assert ticket["status"] == "RECEIVED"

    fetched = _get(live_api, f"/tickets/{ticket['ticket_id']}")
    assert fetched.status_code == 200
    assert fetched.json()["query"] == "How do I set up my NovaCart device?"

    empty = _post(live_api, "/tickets", {"customer_name": "Rahul", "query": "   "})
    assert empty.status_code == 422

    missing = _get(live_api, "/tickets/TKT-DOES-NOT-EXIST")
    assert missing.status_code == 404
    assert missing.json()["error"] == "ticket_not_found"


def test_policy_review_requires_classification(live_api: str) -> None:
    ticket = _create_ticket(live_api, "I was charged twice this month.", "Billing User")
    response = _post(live_api, "/policy/review", {"ticket_id": ticket["ticket_id"]})
    assert response.status_code == 409
    assert response.json()["error"] == "invalid_state"


def test_supervisor_decision_requires_pending_approval(live_api: str) -> None:
    ticket = _create_ticket(live_api, "Where is my invoice?", "Invoice User")
    response = _post(
        live_api,
        "/supervisor/decision",
        {
            "ticket_id": ticket["ticket_id"],
            "decision": "APPROVE",
            "supervisor_name": "Asha Rao",
        },
    )
    assert response.status_code == 409
    assert response.json()["error"] == "no_pending_approval"


def test_exception_workflow_corrects_promise_and_requires_approval(live_api: str) -> None:
    with runtime_stubs(
        classifier_responses=[EXCEPTION_CLASSIFICATION],
        reviewer_responses=[POLICY_MODEL_SAYS_COMPLIANT],
        billing_answer="Your refund will definitely arrive tomorrow.",
    ):
        ticket = _create_ticket(live_api, EXCEPTION_QUERY, "Rahul")
        ticket_id = ticket["ticket_id"]

        classified = _post(live_api, "/classify", {"ticket_id": ticket_id})
        assert classified.status_code == 200, classified.text
        body = classified.json()
        assert body["classification"]["category"] == "POLICY_EXCEPTION"
        assert body["classification"]["specialist"] == "billing-specialist"
        assert body["classification"]["exception_requested"] is True
        assert body["a2a_task"]["status"] == "COMPLETED"
        assert body["a2a_task"]["evidence_count"] >= 1

        state = _get(live_api, f"/tickets/{ticket_id}").json()
        assert state["specialist_response"]["answer"] == (
            "Your refund will definitely arrive tomorrow."
        )
        assert state["a2a_task_id"].startswith("TASK-")

        reviewed = _post(live_api, "/policy/review", {"ticket_id": ticket_id})
        assert reviewed.status_code == 200, reviewed.text
        review_body = reviewed.json()
        review = review_body["policy_review"]
        assert review["compliant"] is False
        assert any(
            violation["type"] == "UNSUPPORTED_PROMISE"
            for violation in review["violations"]
        )
        assert "tomorrow" not in review_body["draft_response"].lower()
        assert review_body["requires_supervisor"] is True
        assert review_body["approval_type"] == "EXCEPTION"
        assert review_body["ticket_status"] == "SUPERVISOR_REVIEW"

        pending = _get(live_api, "/approvals/pending").json()
        assert any(item["ticket_id"] == ticket_id for item in pending["approvals"])

        decision = _post(
            live_api,
            "/supervisor/decision",
            {
                "ticket_id": ticket_id,
                "decision": "APPROVE",
                "supervisor_name": "Asha Rao",
                "notes": "One-time goodwill exception approved.",
            },
        )
        assert decision.status_code == 200, decision.text
        decision_body = decision.json()
        assert decision_body["approval_state"] == "APPROVED"
        assert "Asha Rao" in decision_body["final_response"]
        assert "approved an exception" in decision_body["final_response"]
        assert "One-time goodwill exception approved." in decision_body["final_response"]
        assert "will review" not in decision_body["final_response"].lower()
        assert (
            "sent for supervisor review"
            not in decision_body["final_response"].lower()
        )

        responded = _post(live_api, f"/tickets/{ticket_id}/respond")
        assert responded.status_code == 200
        assert responded.json()["status"] == "RESPONDED"

        resolved = _post(live_api, f"/tickets/{ticket_id}/resolve")
        assert resolved.status_code == 200
        assert resolved.json()["status"] == "RESOLVED"

        final_state = _get(live_api, f"/tickets/{ticket_id}").json()
        assert final_state["approval_state"] == "APPROVED"
        statuses = [event["status"] for event in final_state["events"]]
        for expected in (
            "RECEIVED",
            "CLASSIFIED",
            "ASSIGNED",
            "SPECIALIST_PROCESSING",
            "POLICY_REVIEW",
            "SUPERVISOR_REVIEW",
            "APPROVED",
            "RESPONDED",
            "RESOLVED",
        ):
            assert expected in statuses
        assert final_state["policy_review"] is not None
        assert final_state["final_response"]


def test_rejected_response_is_policy_safe(live_api: str) -> None:
    with runtime_stubs(
        classifier_responses=[BILLING_CLASSIFICATION],
        reviewer_responses=[POLICY_MODEL_SAYS_COMPLIANT],
        billing_answer="You will definitely receive your refund tomorrow.",
    ):
        ticket = _create_ticket(live_api, "I was charged twice this month.", "Meera")
        ticket_id = ticket["ticket_id"]
        assert _post(live_api, "/classify", {"ticket_id": ticket_id}).status_code == 200

        reviewed = _post(live_api, "/policy/review", {"ticket_id": ticket_id})
        assert reviewed.status_code == 200, reviewed.text
        assert reviewed.json()["approval_type"] == "FINAL"
        assert "tomorrow" not in reviewed.json()["draft_response"].lower()

        decision = _post(
            live_api,
            "/supervisor/decision",
            {
                "ticket_id": ticket_id,
                "decision": "REJECT",
                "supervisor_name": "Vikram Sen",
            },
        )
        assert decision.status_code == 200, decision.text
        body = decision.json()
        assert body["ticket_status"] == "REJECTED"
        assert "did not approve" in body["final_response"]
        assert "tomorrow" not in body["final_response"].lower()

        responded = _post(live_api, f"/tickets/{ticket_id}/respond")
        assert responded.status_code == 200
        assert responded.json()["status"] == "RESPONDED"


def test_revision_loop_then_approval(live_api: str) -> None:
    with runtime_stubs(
        classifier_responses=[BILLING_CLASSIFICATION],
        reviewer_responses=[POLICY_MODEL_SAYS_COMPLIANT, POLICY_MODEL_SAYS_COMPLIANT],
        billing_answer="You will definitely receive your refund tomorrow.",
    ):
        ticket = _create_ticket(live_api, "I was charged twice this month.", "Anita")
        ticket_id = ticket["ticket_id"]
        assert _post(live_api, "/classify", {"ticket_id": ticket_id}).status_code == 200
        first_review = _post(live_api, "/policy/review", {"ticket_id": ticket_id})
        assert first_review.status_code == 200, first_review.text
        first_task_id = _get(live_api, f"/tickets/{ticket_id}").json()["a2a_task_id"]

        revise = _post(
            live_api,
            "/supervisor/decision",
            {
                "ticket_id": ticket_id,
                "decision": "REVISE",
                "supervisor_name": "Vikram Sen",
                "notes": "Remove the promise and state the 2 business day investigation.",
            },
        )
        assert revise.status_code == 200, revise.text
        revise_body = revise.json()
        assert revise_body["decision"] == "REVISE"
        assert revise_body["approval_state"] == "PENDING"
        assert revise_body["ticket_status"] == "SUPERVISOR_REVIEW"

        state = _get(live_api, f"/tickets/{ticket_id}").json()
        assert state["a2a_task_id"] != first_task_id
        assert any(
            event["status"] == "REVISION_REQUESTED" for event in state["events"]
        )
        assert "tomorrow" not in (state["draft_response"] or "").lower()

        approve = _post(
            live_api,
            "/supervisor/decision",
            {
                "ticket_id": ticket_id,
                "decision": "APPROVE",
                "supervisor_name": "Vikram Sen",
            },
        )
        assert approve.status_code == 200, approve.text
        assert approve.json()["approval_state"] == "APPROVED"
        assert approve.json()["final_response"]


def test_unknown_query_escalates_through_policy_review(live_api: str) -> None:
    with runtime_stubs(
        classifier_responses=[UNKNOWN_CLASSIFICATION],
        reviewer_responses=[POLICY_MODEL_SAYS_COMPLIANT],
    ):
        ticket = _create_ticket(
            live_api, "What is the CEO's personal phone number?", "Curious User"
        )
        ticket_id = ticket["ticket_id"]
        classified = _post(live_api, "/classify", {"ticket_id": ticket_id})
        assert classified.status_code == 200, classified.text
        body = classified.json()
        assert body["classification"]["category"] == "UNKNOWN"
        assert body["a2a_task"] is None
        assert body["ticket_status"] == "ESCALATED"

        reviewed = _post(live_api, "/policy/review", {"ticket_id": ticket_id})
        assert reviewed.status_code == 200, reviewed.text
        review_body = reviewed.json()
        assert review_body["requires_supervisor"] is True
        assert review_body["approval_type"] == "FINAL"
        assert review_body["ticket_status"] == "SUPERVISOR_REVIEW"


def test_knowledge_rebuild_endpoint(live_api: str) -> None:
    response = _post(live_api, "/knowledge/rebuild", timeout=180)
    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] > 20
    assert body["documents"] == 10
