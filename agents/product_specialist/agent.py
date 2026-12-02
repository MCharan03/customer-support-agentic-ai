"""Product Specialist. Invoked by the A2A server, not by the classifier directly."""

from agents.product_specialist.prompt import PRODUCT_SYSTEM
from agents.specialist_base import SpecialistAgent

product_specialist = SpecialistAgent(
    name="product-specialist",
    system_prompt=PRODUCT_SYSTEM,
    topics=["product"],
)
