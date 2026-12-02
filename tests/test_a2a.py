"""A2A: real HTTP task submission, completion, and lookup."""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from a2a.client import A2AClient
from a2a.protocol import A2ATaskRequest
from a2a.server import get_registration, register_agent
from agents.classifier.agent import QueryClassifierAgent
from errors import ServiceError
from models.schemas import Evidence, SpecialistResult
from tests.fakes import BILLING_CLASSIFICATION, ScriptedLLM


def test_a2a_agent_catalog(live_api: str) -> None:
    response = httpx.get(f"{live_api}/a2a/agents", timeout=10)
    assert response.status_code == 200
    body = response.json()
    names = {agent["name"] for agent in body["agents"]}
    assert {"product-specialist", "billing-specialist"} <= names
    assert body["protocol"].startswith("novacart-a2a")


def test_classifier_routes_to_billing_specialist_over_http(live_api: str) -> None:
    registration = get_registration("billing-specialist")
    assert registration is not None and registration.handler is not None
    captured: dict[str, Any] = {}

    def stub_handler(message: A2ATaskRequest) -> SpecialistResult:
        captured["message"] = message
        return SpecialistResult(
            answer="NovaCart will investigate the duplicate charge within 2 business days.",
            evidence=[
                Evidence(
                    source="billing_policy.md",
                    section="3.2",
                    text="NovaCart investigates reported duplicate charges within 2 business days.",
                    score=0.9,
                )
            ],
            confidence=0.91,
            requires_escalation=False,
        )

    register_agent(
        "billing-specialist",
        stub_handler,
        description="test stub",
        tasks=["analyze_billing_query"],
    )
    try:
        agent = QueryClassifierAgent(llm=ScriptedLLM([BILLING_CLASSIFICATION]))
        classification = agent.classify(
            "TKT-A2A-1", "I was charged twice this month."
        )
        assert classification.specialist == "billing-specialist"

        result = agent.route_via_a2a(
            classification, "I was charged twice this month."
        )

        assert result.status == "COMPLETED"
        assert result.receiver == "billing-specialist"
        assert result.task_id.startswith("TASK-")
        assert result.result is not None
        assert result.result.confidence == 0.91
        assert result.evidence[0].source == "billing_policy.md"
        assert captured["message"].sender == "query-classifier"
        assert captured["message"].payload["intent"] == "duplicate_charge"

        fetched = A2AClient(base_url=live_api).get_task(result.task_id)
        assert fetched.status == "COMPLETED"
        assert fetched.task_id == result.task_id
        assert fetched.evidence[0].section == "3.2"
    finally:
        register_agent(
            "billing-specialist",
            registration.handler,
            description=registration.description,
            tasks=registration.tasks,
        )


def test_missing_a2a_task_returns_404(live_api: str) -> None:
    response = httpx.get(f"{live_api}/a2a/tasks/TASK-DOES-NOT-EXIST", timeout=10)
    assert response.status_code == 404


def test_unknown_receiver_is_rejected(live_api: str) -> None:
    client = A2AClient(base_url=live_api)
    message = A2ATaskRequest(
        sender="query-classifier",
        receiver="ghost-agent",
        task="analyze_billing_query",
        ticket_id="TKT-A2A-404",
        payload={"query": "I was charged twice"},
    )
    with pytest.raises(ServiceError) as exc:
        client.send_task(message)
    assert exc.value.code == "unknown_agent"
