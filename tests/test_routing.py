"""Specialist routing hints must match whole words, not substrings."""

from __future__ import annotations

from agents.routing import _specialist_for_mixed_query


def test_failed_is_not_treated_as_led_hint() -> None:
    query = "This is the third time you have failed me. I am furious."
    assert _specialist_for_mixed_query(query) == "billing-specialist"


def test_hub_complaint_still_routes_to_product_specialist() -> None:
    assert (
        _specialist_for_mixed_query("The Hub setup failed and the LED is red.")
        == "product-specialist"
    )


def test_billing_complaint_routes_to_billing_specialist() -> None:
    assert (
        _specialist_for_mixed_query("I was charged twice and want a refund.")
        == "billing-specialist"
    )
