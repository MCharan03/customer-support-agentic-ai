"""Application errors that become explicit API responses."""

from __future__ import annotations


class ServiceError(Exception):
    """A failure the API should return to the caller. Never swallowed."""

    def __init__(
        self,
        message: str,
        status_code: int = 400,
        code: str = "error",
        ticket_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.ticket_id = ticket_id
