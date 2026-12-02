"""Shared specialist behaviour: retrieve evidence, then ask the local model."""

from __future__ import annotations

from a2a.protocol import A2ATaskRequest
from agents.prompt_guard import UNTRUSTED_NOTE, untrusted_block
from errors import ServiceError
from llm.ollama_client import OllamaClient
from llm.structured import complete_structured
from logging_setup import stage_log
from models.schemas import SpecialistLLMOutput, SpecialistResult
from retrieval.retriever import retrieve_with_fallback

INSUFFICIENT = (
    "I do not have enough NovaCart documentation to answer this confidently. "
    "More investigation or escalation is required."
)


class SpecialistAgent:
    def __init__(self, name: str, system_prompt: str, topics: list[str]) -> None:
        self.name = name
        self.system_prompt = system_prompt
        self.topics = topics
        self.llm = OllamaClient()

    def handle(self, message: A2ATaskRequest) -> SpecialistResult:
        query = str(message.payload.get("query", "")).strip()
        if not query:
            raise ServiceError("A2A payload is missing the customer query", 422, "empty_query", message.ticket_id)
        evidence = retrieve_with_fallback(query, self.topics)
        if not evidence:
            stage_log("SPECIALIST", f"{self.name} has insufficient evidence")
            return SpecialistResult(
                answer=INSUFFICIENT,
                evidence=[],
                confidence=0.2,
                requires_escalation=True,
                insufficient_evidence=True,
            )
        user = _prompt(message, evidence)
        parsed = complete_structured(self.llm, self.system_prompt, user, SpecialistLLMOutput)
        if not isinstance(parsed, SpecialistLLMOutput):
            raise ServiceError("Specialist returned an unexpected payload", 502, "invalid_llm_output", message.ticket_id)
        stage_log("SPECIALIST", "response generated")
        return SpecialistResult(
            answer=parsed.answer,
            evidence=evidence,
            confidence=parsed.confidence,
            requires_escalation=parsed.requires_escalation,
            insufficient_evidence=False,
        )


def _prompt(message: A2ATaskRequest, evidence) -> str:
    passages = []
    for index, item in enumerate(evidence, start=1):
        passages.append(
            f"[{index}] source={item.source} section={item.section}\n{item.text}"
        )
    payload = message.payload
    revision = str(payload.get("revision_notes") or "").strip()
    revision_block = (
        "\nSupervisor revision notes to address, staying inside policy:\n"
        + untrusted_block("revision_notes", revision)
        + "\n"
        if revision
        else ""
    )
    return (
        f"Ticket: {message.ticket_id}\n"
        f"Task: {message.task}\n"
        f"Category: {payload.get('category', '')}\n"
        f"Intent: {payload.get('intent', '')}\n"
        f"{UNTRUSTED_NOTE}\n"
        f"{untrusted_block('customer_query', payload.get('query', ''))}\n"
        f"{revision_block}\n"
        "Evidence passages. Use these NovaCart passages only. "
        "Do not add product facts, prices, timelines, or promises that are not in the passages.\n"
        + "\n\n".join(passages)
    )
