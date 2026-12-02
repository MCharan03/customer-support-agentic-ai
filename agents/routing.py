"""Map a classification to the specialist that should receive an A2A task."""

from __future__ import annotations

import re

PRODUCT_HINTS = (
    "device",
    "hub",
    "setup",
    "set up",
    "pairing",
    "wifi",
    "wi-fi",
    "firmware",
    "led",
    "troubleshoot",
    "reset",
    "feature",
)
BILLING_HINTS = (
    "charge",
    "charged",
    "invoice",
    "billing",
    "payment",
    "subscription",
    "refund",
    "cancel",
    "duplicate",
    "price",
    "plan",
)

Route = tuple[str | None, str | None, bool, bool]


def route_for(category: str, query: str) -> Route:
    """Return receiver, task name, requires_specialist, force_escalation."""
    if category in {"COMPLAINT", "POLICY_EXCEPTION"}:
        receiver = _specialist_for_mixed_query(query)
        task = "analyze_policy_exception" if category == "POLICY_EXCEPTION" else "analyze_complaint"
        return receiver, task, True, True
    table: dict[str, Route] = {
        "PRODUCT": ("product-specialist", "analyze_product_query", True, False),
        "TECHNICAL": ("product-specialist", "analyze_technical_query", True, False),
        "BILLING": ("billing-specialist", "analyze_billing_query", True, False),
        "REFUND": ("billing-specialist", "analyze_refund_query", True, False),
        "CANCELLATION": ("billing-specialist", "analyze_cancellation_query", True, False),
        "UNKNOWN": (None, None, False, True),
    }
    return table.get(category, (None, None, False, True))


def _hint_count(text: str, hints: tuple[str, ...]) -> int:
    """Count whole-word hints. Substring matching turns "failed" into "led"."""
    return sum(
        1 for hint in hints if re.search(rf"\b{re.escape(hint)}\b", text)
    )


def _specialist_for_mixed_query(query: str) -> str:
    text = query.lower()
    product = _hint_count(text, PRODUCT_HINTS)
    billing = _hint_count(text, BILLING_HINTS)
    if product > billing:
        return "product-specialist"
    return "billing-specialist"
