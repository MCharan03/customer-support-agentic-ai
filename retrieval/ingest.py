"""Rebuild the local ChromaDB knowledge base from the knowledge directory."""

from __future__ import annotations

import argparse
import json

from config import get_settings, resolve_path
from logging_setup import stage_log
from retrieval.document_loader import chunk_document, load_knowledge
from retrieval.embeddings import get_embedder
from retrieval.vector_store import COLLECTION, get_store


def ingest_knowledge(rebuild: bool = True) -> dict:
    settings = get_settings()
    directory = resolve_path(settings.knowledge_dir)
    documents = load_knowledge(directory)
    chunks = []
    for document in documents:
        chunks.extend(chunk_document(document))
    if rebuild:
        stored = get_store().add_chunks(chunks)
    else:
        stored = get_store().count()
    result = {
        "documents": len(documents),
        "chunks": stored if rebuild else len(chunks),
        "collection": COLLECTION,
        "embedding_provider": get_embedder().name,
        "knowledge_dir": str(directory),
    }
    stage_log("RAG", f"indexed {result['chunks']} chunks from {result['documents']} documents")
    return result


def ensure_knowledge() -> dict:
    if get_store().count() == 0:
        return ingest_knowledge(rebuild=True)
    return {
        "documents": None,
        "chunks": get_store().count(),
        "collection": COLLECTION,
        "embedding_provider": get_embedder().name,
        "rebuilt": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest NovaCart knowledge into ChromaDB")
    parser.add_argument("--no-rebuild", action="store_true", help="Report the current index without replacing it")
    args = parser.parse_args()
    if args.no_rebuild:
        result = ensure_knowledge()
    else:
        result = ingest_knowledge(rebuild=True)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
