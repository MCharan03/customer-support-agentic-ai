"""SQLite ticket store. This is the system of record n8n updates through the API."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from config import get_settings, sqlite_path

SCHEMA = """
CREATE TABLE IF NOT EXISTS counters (
    name TEXT PRIMARY KEY,
    value INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    ticket_id TEXT PRIMARY KEY,
    customer_name TEXT NOT NULL,
    customer_email TEXT,
    query TEXT NOT NULL,
    status TEXT NOT NULL,
    category TEXT,
    intent TEXT,
    priority TEXT,
    confidence REAL,
    requires_specialist INTEGER,
    requires_escalation INTEGER,
    exception_requested INTEGER NOT NULL DEFAULT 0,
    assigned_agent TEXT,
    a2a_task_id TEXT,
    specialist_response TEXT,
    policy_review TEXT,
    approval_state TEXT NOT NULL DEFAULT 'NOT_REQUESTED',
    supervisor_name TEXT,
    supervisor_notes TEXT,
    revision_notes TEXT,
    draft_response TEXT,
    final_response TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ticket_id TEXT NOT NULL,
    status TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS a2a_tasks (
    task_id TEXT PRIMARY KEY,
    sender TEXT NOT NULL,
    receiver TEXT NOT NULL,
    task TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL,
    result TEXT,
    evidence TEXT,
    error TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_ticket ON events(ticket_id, id);
CREATE INDEX IF NOT EXISTS idx_tickets_created ON tickets(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_tickets_approval ON tickets(approval_state);
CREATE INDEX IF NOT EXISTS idx_tasks_ticket ON a2a_tasks(ticket_id);
"""

JSON_FIELDS = {"specialist_response", "policy_review"}
BOOL_FIELDS = {"requires_specialist", "requires_escalation", "exception_requested"}
TICKET_FIELDS = {
    "customer_name",
    "customer_email",
    "query",
    "status",
    "category",
    "intent",
    "priority",
    "confidence",
    "requires_specialist",
    "requires_escalation",
    "exception_requested",
    "assigned_agent",
    "a2a_task_id",
    "specialist_response",
    "policy_review",
    "approval_state",
    "supervisor_name",
    "supervisor_notes",
    "revision_notes",
    "draft_response",
    "final_response",
}


def utcnow() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat()


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, check_same_thread=False)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        return connection

    def init(self) -> None:
        with self._lock, self.connect() as connection:
            connection.executescript(SCHEMA)
            connection.execute(
                "INSERT OR IGNORE INTO counters(name, value) VALUES ('ticket', 1000)"
            )
            connection.execute(
                "INSERT OR IGNORE INTO schema_meta(key, value) VALUES ('schema_version', '2')"
            )

    def next_ticket_id(self) -> str:
        with self._lock, self.connect() as connection:
            row = connection.execute(
                "SELECT value FROM counters WHERE name = 'ticket'"
            ).fetchone()
            value = int(row["value"]) + 1
            connection.execute(
                "UPDATE counters SET value = ? WHERE name = 'ticket'",
                (value,),
            )
            return f"TKT-{value}"

    def insert_ticket(
        self,
        ticket_id: str,
        customer_name: str,
        customer_email: str | None,
        query: str,
    ) -> dict[str, Any]:
        now = utcnow()
        with self._lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO tickets (
                    ticket_id, customer_name, customer_email, query, status,
                    exception_requested, approval_state, created_at, updated_at
                ) VALUES (?, ?, ?, ?, 'RECEIVED', 0, 'NOT_REQUESTED', ?, ?)
                """,
                (ticket_id, customer_name, customer_email, query, now, now),
            )
            connection.execute(
                "INSERT INTO events(ticket_id, status, message, created_at) VALUES (?, ?, ?, ?)",
                (ticket_id, "RECEIVED", f"{ticket_id} received", now),
            )
        return self.get_ticket(ticket_id)  # type: ignore[return-value]

    def update_ticket(self, ticket_id: str, **fields: Any) -> None:
        unknown = set(fields) - TICKET_FIELDS
        if unknown:
            raise ValueError(f"Unknown ticket fields: {sorted(unknown)}")
        assignments: list[str] = []
        values: list[Any] = []
        for key, value in fields.items():
            if key in JSON_FIELDS and value is not None and not isinstance(value, str):
                value = json.dumps(value)
            if key in BOOL_FIELDS and value is not None:
                value = int(bool(value))
            assignments.append(f"{key} = ?")
            values.append(value)
        assignments.append("updated_at = ?")
        values.append(utcnow())
        values.append(ticket_id)
        sql = f"UPDATE tickets SET {', '.join(assignments)} WHERE ticket_id = ?"
        with self._lock, self.connect() as connection:
            cursor = connection.execute(sql, values)
            if cursor.rowcount == 0:
                raise KeyError(ticket_id)

    def add_event(self, ticket_id: str, status: str, message: str) -> None:
        with self._lock, self.connect() as connection:
            connection.execute(
                "INSERT INTO events(ticket_id, status, message, created_at) VALUES (?, ?, ?, ?)",
                (ticket_id, status, message, utcnow()),
            )

    def get_ticket(self, ticket_id: str) -> dict[str, Any] | None:
        with self._lock, self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM tickets WHERE ticket_id = ?",
                (ticket_id,),
            ).fetchone()
            if row is None:
                return None
            events = connection.execute(
                "SELECT status, message, created_at FROM events WHERE ticket_id = ? ORDER BY id",
                (ticket_id,),
            ).fetchall()
        data = _decode_ticket(row)
        data["events"] = [dict(event) for event in events]
        return data

    def list_tickets(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._lock, self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tickets ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        tickets = []
        for row in rows:
            data = _decode_ticket(row)
            data["events"] = []
            tickets.append(data)
        return tickets

    def list_pending_approvals(self) -> list[dict[str, Any]]:
        with self._lock, self.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM tickets WHERE approval_state = 'PENDING' ORDER BY updated_at DESC"
            ).fetchall()
        approvals = []
        for row in rows:
            data = _decode_ticket(row)
            data["events"] = []
            approvals.append(data)
        return approvals

    def save_task(
        self,
        task_id: str,
        sender: str,
        receiver: str,
        task: str,
        ticket_id: str,
        payload: dict[str, Any],
        status: str,
        timestamp: str,
        result: dict[str, Any] | None = None,
        evidence: list[dict[str, Any]] | None = None,
        error: str | None = None,
    ) -> None:
        now = utcnow()
        with self._lock, self.connect() as connection:
            connection.execute(
                """
                INSERT INTO a2a_tasks (
                    task_id, sender, receiver, task, ticket_id, payload, status,
                    result, evidence, error, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(task_id) DO UPDATE SET
                    status = excluded.status,
                    result = excluded.result,
                    evidence = excluded.evidence,
                    error = excluded.error,
                    updated_at = excluded.updated_at
                """,
                (
                    task_id,
                    sender,
                    receiver,
                    task,
                    ticket_id,
                    json.dumps(payload),
                    status,
                    json.dumps(result) if result is not None else None,
                    json.dumps(evidence or []),
                    error,
                    timestamp,
                    now,
                ),
            )

    def get_task(self, task_id: str) -> dict[str, Any] | None:
        with self._lock, self.connect() as connection:
            row = connection.execute(
                "SELECT * FROM a2a_tasks WHERE task_id = ?",
                (task_id,),
            ).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["payload"] = json.loads(data["payload"])
        data["result"] = json.loads(data["result"]) if data["result"] else None
        data["evidence"] = json.loads(data["evidence"]) if data["evidence"] else []
        data["timestamp"] = data["created_at"]
        return data


def _decode_ticket(row: sqlite3.Row) -> dict[str, Any]:
    data = dict(row)
    for key in JSON_FIELDS:
        raw = data.get(key)
        data[key] = json.loads(raw) if raw else None
    for key in BOOL_FIELDS:
        if data.get(key) is None:
            continue
        data[key] = bool(data[key])
    return data


_database: Database | None = None


def get_db() -> Database:
    global _database
    if _database is None:
        _database = Database(sqlite_path(get_settings().database_url))
        _database.init()
    return _database


def reset_db_for_tests() -> None:
    """Drop the cached connection so tests can point at a fresh file."""
    global _database
    _database = None
