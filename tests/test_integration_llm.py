"""Integration checks against the locally running Ollama model.

These are marked `integration` because they call the real model configured in
.env. Run them with: pytest -m integration
"""

from __future__ import annotations

import pytest

from agents.classifier.agent import QueryClassifierAgent

pytestmark = pytest.mark.integration


def test_ollama_classifies_product_query() -> None:
    agent = QueryClassifierAgent()
    result = agent.classify(
        "TKT-LLM-1", "How do I set up my NovaCart device?"
    )
    assert result.category == "PRODUCT"
    assert result.specialist == "product-specialist"
    assert result.requires_specialist is True


def test_ollama_classifies_billing_query() -> None:
    agent = QueryClassifierAgent()
    result = agent.classify("TKT-LLM-2", "I was charged twice this month.")
    assert result.category == "BILLING"
    assert result.specialist == "billing-specialist"
    assert result.priority == "HIGH"


def test_ollama_classifies_exception_query() -> None:
    agent = QueryClassifierAgent()
    result = agent.classify(
        "TKT-LLM-3",
        "I know refunds are not allowed after 30 days, but please make an exception.",
    )
    assert result.exception_requested is True
    assert result.requires_escalation is True
