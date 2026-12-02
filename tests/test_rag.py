"""RAG: ingested NovaCart documents are retrievable with source metadata."""

from __future__ import annotations

from retrieval.ingest import ingest_knowledge
from retrieval.retriever import retrieve


def test_knowledge_base_indexes_all_documents() -> None:
    result = ingest_knowledge(rebuild=True)
    assert result["documents"] == 10
    assert result["chunks"] > 20


def test_retrieved_evidence_contains_policy_information() -> None:
    evidence = retrieve(
        "duplicate charge refund 5 to 7 business days 30 days supervisor",
        top_k=6,
    )
    assert evidence
    joined = " ".join(item.text.lower() for item in evidence)
    sources = {item.source for item in evidence}

    assert "duplicate" in joined
    assert "billing_policy.md" in sources or "refund_policy.md" in sources
    assert all(item.source.endswith(".md") for item in evidence)
    assert all(item.section for item in evidence)


def test_retrieval_is_topic_filtered() -> None:
    product = retrieve("How do I pair the NovaCart Hub?", top_k=4, topics=["product"])
    assert product
    assert all(item.source in {"product_faq.md", "novacart_product_manual.md"} for item in product)


def test_evidence_text_is_grounded_in_novacart_documents() -> None:
    evidence = retrieve("setup NovaCart Hub pairing LED", top_k=3)
    text = " ".join(item.text for item in evidence)
    assert "NovaCart" in text or "Hub" in text
