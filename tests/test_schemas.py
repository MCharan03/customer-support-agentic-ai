"""Messy LLM JSON must not crash the workflow."""

from __future__ import annotations

from models.schemas import LLMClassification, SpecialistLLMOutput


def test_null_confidence_defaults_to_half() -> None:
    classification = LLMClassification(category="BILLING", confidence=None)
    specialist = SpecialistLLMOutput(answer="A grounded answer.", confidence=None)

    assert classification.confidence == 0.5
    assert specialist.confidence == 0.5


def test_non_numeric_confidence_defaults_and_percent_is_normalized() -> None:
    assert LLMClassification(category="BILLING", confidence="high").confidence == 0.5
    assert LLMClassification(category="BILLING", confidence="95").confidence == 0.95
    assert SpecialistLLMOutput(answer="Answer", confidence=50).confidence == 0.5
