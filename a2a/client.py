"""A2A HTTP client used by the Query Classifier and supervisor revision flow."""

from __future__ import annotations

import httpx
from pydantic import ValidationError

from a2a.protocol import A2ATaskRequest, A2ATaskResponse
from config import get_settings
from errors import ServiceError
from logging_setup import stage_log


class A2AClient:
    def __init__(self, base_url: str | None = None, timeout: float | None = None) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.a2a_base_url).rstrip("/")
        self.timeout = timeout or settings.a2a_timeout_seconds

    def send_task(self, message: A2ATaskRequest) -> A2ATaskResponse:
        stage_log(
            "A2A",
            f"sending task {message.task_id} {message.sender} -> {message.receiver}",
        )
        payload = message.model_dump(mode="json")
        data = self._request("POST", "/a2a/tasks", payload)
        return self._to_response(data)

    def get_task(self, task_id: str) -> A2ATaskResponse:
        data = self._request("GET", f"/a2a/tasks/{task_id}")
        return self._to_response(data)

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        url = f"{self.base_url}{path}"
        try:
            response = httpx.request(method, url, json=payload, timeout=self.timeout)
        except httpx.TimeoutException as exc:
            stage_log("A2A", f"timeout talking to {url}", level=40)
            raise ServiceError(
                f"A2A request to {url} timed out after {self.timeout:.0f}s",
                504,
                "a2a_timeout",
            ) from exc
        except httpx.HTTPError as exc:
            stage_log("A2A", f"A2A service unavailable at {url}: {exc}", level=40)
            raise ServiceError(
                f"A2A service is unavailable at {url}: {exc}. "
                "Start the API with `python main.py serve`.",
                503,
                "a2a_unavailable",
            ) from exc

        if response.status_code == 404:
            raise ServiceError(
                f"A2A target not found: {response.text[:300]}", 502, "unknown_agent"
            )
        if response.status_code >= 400:
            raise ServiceError(
                f"A2A call failed with HTTP {response.status_code}: {response.text[:300]}",
                502,
                "a2a_error",
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise ServiceError(
                f"A2A returned a non-JSON body: {response.text[:300]}",
                502,
                "invalid_a2a_response",
            ) from exc
        if not isinstance(body, dict):
            raise ServiceError("A2A returned a JSON value that is not an object", 502, "invalid_a2a_response")
        return body

    @staticmethod
    def _to_response(data: dict) -> A2ATaskResponse:
        try:
            return A2ATaskResponse.model_validate(data)
        except ValidationError as exc:
            raise ServiceError(
                f"A2A returned a malformed task response: {exc}", 502, "invalid_a2a_response"
            ) from exc
