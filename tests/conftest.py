"""Test environment: isolated SQLite, offline embedder, and a live API server."""

from __future__ import annotations

import os
import socket
import threading
import time
import uuid
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "data" / f"test-{uuid.uuid4().hex[:8]}"
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


API_PORT = _free_port()
API_URL = f"http://127.0.0.1:{API_PORT}"

# Set before any project module imports config.get_settings().
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ["CHROMA_PATH"] = (ARTIFACTS / "chroma").as_posix()
os.environ["DATABASE_URL"] = "sqlite:///" + (ARTIFACTS / "tickets.db").as_posix()
os.environ["KNOWLEDGE_DIR"] = (ROOT / "knowledge").as_posix()
os.environ["LOG_LEVEL"] = "WARNING"
os.environ["LOG_FILE"] = (ARTIFACTS / "novacart-test.log").as_posix()
os.environ["A2A_BASE_URL"] = API_URL
os.environ["N8N_BASE_URL"] = ""


@pytest.fixture(scope="session", autouse=True)
def knowledge_base() -> dict:
    from retrieval.ingest import ingest_knowledge

    result = ingest_knowledge(rebuild=True)
    assert result["chunks"] > 0, "knowledge ingest produced no chunks"
    return result


@pytest.fixture(scope="session")
def live_api() -> str:
    import uvicorn

    from api.main import app

    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=API_PORT,
        log_level="warning",
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True, name="novacart-test-api")
    thread.start()
    deadline = time.time() + 90
    while time.time() < deadline:
        try:
            response = httpx.get(f"{API_URL}/openapi.json", timeout=1.0)
            if response.status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.25)
    else:
        raise RuntimeError(f"API did not start on {API_URL}")
    yield API_URL
    server.should_exit = True
    thread.join(timeout=10)
