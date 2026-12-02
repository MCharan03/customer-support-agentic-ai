"""Similarity retrieval. Evidence returned here is the only evidence agents may cite."""

from __future__ import annotations

from config import get_settings
from logging_setup import stage_log
from models.schemas import Evidence
from retrieval.vector_store import get_store


def retrieve(query: str, top_k: int | None = None, topics: list[str] | None = None) -> list[Evidence]:
    settings = get_settings()
    limit = top_k or settings.retrieval_top_k
    rows = get_store().query(query, top_k=limit, topics=topics)
    evidence = [
        Evidence(
            source=row["source"],
            section=row["section"],
            text=row["text"],
            score=row["score"],
        )
        for row in rows
        if row.get("text")
    ]
    stage_log("RAG", f"retrieved {len(evidence)} evidence chunks")
    if evidence:
        sources = list(dict.fromkeys(item.source for item in evidence))
        stage_log("RAG", "sources=" + ",".join(sources))
    return evidence


def retrieve_with_fallback(query: str, topics: list[str], top_k: int | None = None) -> list[Evidence]:
    """Prefer topic-matched chunks, then widen the search when the filter is too thin."""
    primary = retrieve(query, top_k=top_k, topics=topics)
    if len(primary) >= 2:
        return primary
    wider = retrieve(query, top_k=top_k)
    return _merge(primary, wider)


def _merge(primary: list[Evidence], wider: list[Evidence]) -> list[Evidence]:
    seen = {(item.source, item.section, item.text) for item in primary}
    merged = list(primary)
    for item in wider:
        key = (item.source, item.section, item.text)
        if key not in seen:
            merged.append(item)
            seen.add(key)
    return merged
