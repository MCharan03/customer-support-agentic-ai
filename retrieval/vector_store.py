"""ChromaDB persistence for NovaCart knowledge chunks."""

from __future__ import annotations

from typing import Any

from config import get_settings, resolve_path
from retrieval.embeddings import Embedder, get_embedder

COLLECTION = "novacart_knowledge"


class VectorStore:
    def __init__(self, path: str | None = None, embedder: Embedder | None = None) -> None:
        settings = get_settings()
        self.path = resolve_path(path or settings.chroma_path)
        self.embedder = embedder or get_embedder()
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = None

    def client(self):
        if self._client is None:
            import os

            os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
            import chromadb
            from chromadb.config import Settings as ChromaSettings

            self._client = chromadb.PersistentClient(
                path=str(self.path),
                settings=ChromaSettings(anonymized_telemetry=False),
            )
        return self._client

    def reset_collection(self):
        client = self.client()
        try:
            client.delete_collection(COLLECTION)
        except Exception:
            pass
        return client.get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def collection(self):
        return self.client().get_or_create_collection(
            name=COLLECTION,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return int(self.collection().count())

    def add_chunks(self, chunks: list[Any]) -> int:
        collection = self.reset_collection()
        if not chunks:
            return 0
        batch = 64
        for start in range(0, len(chunks), batch):
            group = chunks[start : start + batch]
            embeddings = self.embedder.embed_documents([chunk.text for chunk in group])
            collection.add(
                ids=[chunk.chunk_id for chunk in group],
                documents=[chunk.text for chunk in group],
                metadatas=[
                    {
                        "source": chunk.source,
                        "section": chunk.section,
                        "doc_type": chunk.doc_type,
                        "topic": chunk.topic,
                        "company": "NovaCart",
                    }
                    for chunk in group
                ],
                embeddings=embeddings,
            )
        return len(chunks)

    def query(self, text: str, top_k: int, topics: list[str] | None = None) -> list[dict[str, Any]]:
        collection = self.collection()
        if collection.count() == 0:
            return []
        embedding = self.embedder.embed_query(text)
        where: dict[str, Any] | None = None
        if topics:
            where = {"topic": topics[0]} if len(topics) == 1 else {"topic": {"$in": topics}}
        result = collection.query(
            query_embeddings=[embedding],
            n_results=min(top_k, collection.count()),
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return _rows(result)


def _rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    rows = []
    for document, metadata, distance in zip(documents, metadatas, distances, strict=False):
        metadata = metadata or {}
        score = None
        if distance is not None:
            score = round(1.0 - float(distance), 4)
        rows.append(
            {
                "source": metadata.get("source", "unknown"),
                "section": str(metadata.get("section", "unknown")),
                "text": document,
                "score": score,
                "topic": metadata.get("topic", ""),
                "doc_type": metadata.get("doc_type", ""),
            }
        )
    return rows


_store: VectorStore | None = None


def get_store() -> VectorStore:
    global _store
    if _store is None:
        _store = VectorStore()
    return _store


def reset_store_for_tests() -> None:
    global _store
    _store = None
