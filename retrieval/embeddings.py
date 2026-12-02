"""Local embedding providers. The default is ONNX MiniLM via ChromaDB."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

from config import get_settings

_TOKEN = re.compile(r"[a-z0-9]{2,}")
_DIM = 384


class Embedder(Protocol):
    name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector)) or 1.0
    return [value / norm for value in vector]


def _hash_embed(text: str) -> list[float]:
    vector = [0.0] * _DIM
    tokens = _TOKEN.findall(text.lower())
    tokens.extend(f"{tokens[index]}_{tokens[index + 1]}" for index in range(len(tokens) - 1))
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "little") % _DIM
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[index] += sign
    return _normalize(vector)


class HashEmbedder:
    """Deterministic local embedder used by tests and offline smoke checks."""

    name = "hash"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [_hash_embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return _hash_embed(text)


class ChromaMiniLMEmbedder:
    """all-MiniLM-L6-v2 running locally through ChromaDB's ONNX runtime."""

    name = "chromadb-minilm"

    def __init__(self) -> None:
        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
        except ImportError as exc:
            raise RuntimeError(
                "ChromaDB is not installed. Install dependencies with pip install -r requirements.txt"
            ) from exc
        self._function = DefaultEmbeddingFunction()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, vector)) for vector in self._call(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    def _call(self, texts: list[str]):
        function = self._function
        if hasattr(function, "embed_documents"):
            return function.embed_documents(texts)
        return function(texts)


class OllamaEmbedder:
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: float) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        import httpx

        from errors import ServiceError

        try:
            response = httpx.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise ServiceError(
                f"Ollama embeddings are unavailable: {exc}",
                503,
                "ollama_unavailable",
            ) from exc
        if response.status_code >= 400:
            raise ServiceError(
                f"Ollama embeddings failed ({response.status_code}): {response.text[:300]}",
                503,
                "ollama_unavailable",
            )
        vector = response.json().get("embedding")
        if not vector:
            raise ServiceError("Ollama returned an empty embedding", 502, "invalid_llm_output")
        return _normalize([float(value) for value in vector])


_embedder: Embedder | None = None


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is not None:
        return _embedder
    settings = get_settings()
    provider = settings.embedding_provider.lower().strip()
    if provider == "hash":
        _embedder = HashEmbedder()
    elif provider == "ollama":
        _embedder = OllamaEmbedder(
            settings.ollama_base_url,
            settings.embedding_model,
            settings.ollama_timeout_seconds,
        )
    elif provider in {"chromadb", "minilm", "onnx"}:
        _embedder = ChromaMiniLMEmbedder()
    else:
        raise RuntimeError(
            f"Unknown EMBEDDING_PROVIDER '{settings.embedding_provider}'. "
            "Use chromadb, ollama, or hash."
        )
    return _embedder


def reset_embedder_for_tests() -> None:
    global _embedder
    _embedder = None
