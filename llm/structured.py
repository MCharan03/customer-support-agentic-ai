"""Validate model JSON into a Pydantic model, with one repair retry."""

from __future__ import annotations

from pydantic import BaseModel, ValidationError

from errors import ServiceError
from llm.ollama_client import OllamaClient
from logging_setup import stage_log


def complete_structured(llm: OllamaClient, system: str, user: str, model_cls: type[BaseModel]) -> BaseModel:
    prompt = user
    last_error: Exception | None = None
    for attempt in range(2):
        try:
            data = llm.chat_json(system, prompt)
            return model_cls.model_validate(data)
        except ServiceError as exc:
            if exc.code != "invalid_llm_output":
                raise
            last_error = exc
        except ValidationError as exc:
            last_error = exc
        stage_log("APP", f"invalid LLM output, retry {attempt + 1}: {last_error}", level=30)
        prompt = (
            f"{user}\n\nThe previous response was invalid. "
            "Return one JSON object that matches the schema and nothing else. "
            f"Error: {last_error}"
        )
    raise ServiceError(
        f"Invalid LLM output after retry: {last_error}",
        502,
        "invalid_llm_output",
    )
