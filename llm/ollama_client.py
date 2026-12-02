"""Ollama chat client. A down or invalid model is an error, not a canned answer."""

from __future__ import annotations

import json
import re

import httpx

from config import get_settings
from errors import ServiceError
from logging_setup import stage_log

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> dict:
    raw = text.strip()
    raw = _FENCE.sub("", raw).strip()
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise ValueError("response did not contain a JSON object") from None
        try:
            parsed = json.loads(raw[start : end + 1])
        except json.JSONDecodeError as exc:
            raise ValueError(f"response was not valid JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError("response JSON was not an object")
    return parsed


class OllamaClient:
    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.model = settings.ollama_model
        self.timeout = settings.ollama_timeout_seconds

    def chat_json(self, system: str, user: str) -> dict:
        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0, "num_predict": 900},
        }
        try:
            response = httpx.post(
                f"{self.base_url}/api/chat",
                json=payload,
                timeout=self.timeout,
            )
        except httpx.TimeoutException as exc:
            stage_log("APP", f"Ollama timed out after {self.timeout}s", level=40)
            raise ServiceError(
                f"Ollama timed out after {self.timeout:.0f}s at {self.base_url}. "
                "Confirm the daemon is running and the model is loaded.",
                504,
                "ollama_unavailable",
            ) from exc
        except httpx.HTTPError as exc:
            stage_log("APP", f"Ollama unavailable: {exc}", level=40)
            raise ServiceError(
                f"Ollama is unavailable at {self.base_url}: {exc}. Start it with `ollama serve`.",
                503,
                "ollama_unavailable",
            ) from exc

        if response.status_code >= 400:
            detail = response.text[:500]
            stage_log("APP", f"Ollama HTTP {response.status_code}: {detail}", level=40)
            if response.status_code == 404:
                raise ServiceError(
                    f"Ollama model '{self.model}' is not available. "
                    f"Pull it with: ollama pull {self.model}",
                    503,
                    "ollama_unavailable",
                )
            raise ServiceError(
                f"Ollama returned HTTP {response.status_code}: {detail}",
                503,
                "ollama_unavailable",
            )

        try:
            body = response.json()
        except json.JSONDecodeError as exc:
            raise ServiceError("Ollama returned a non-JSON HTTP body", 502, "invalid_llm_output") from exc
        content = (body.get("message") or {}).get("content", "")
        if not str(content).strip():
            raise ServiceError("Ollama returned an empty message", 502, "invalid_llm_output")
        try:
            return extract_json(str(content))
        except ValueError as exc:
            raise ServiceError(f"Invalid LLM output: {exc}", 502, "invalid_llm_output") from exc
