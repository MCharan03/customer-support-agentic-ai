"""Billing Specialist. Invoked by the A2A server, not by the classifier directly."""

from agents.billing_specialist.prompt import BILLING_SYSTEM
from agents.specialist_base import SpecialistAgent

billing_specialist = SpecialistAgent(
    name="billing-specialist",
    system_prompt=BILLING_SYSTEM,
    topics=["billing", "subscription", "refund", "cancellation", "exception"],
)
