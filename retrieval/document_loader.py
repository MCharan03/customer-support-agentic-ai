"""Load NovaCart Markdown, text, and PDF knowledge files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_HEADING = re.compile(r"^(#{1,4})\s+(.*\S)\s*$")
_SECTION_NO = re.compile(r"^(\d+(?:\.\d+)*)\b")

TOPIC_BY_FILE = {
    "novacart_product_manual.md": "product",
    "novacart_subscription_manual.md": "subscription",
    "product_faq.md": "product",
    "billing_faq.md": "billing",
    "refund_faq.md": "refund",
    "billing_policy.md": "billing",
    "refund_policy.md": "refund",
    "cancellation_policy.md": "cancellation",
    "support_escalation_policy.md": "escalation",
    "exception_policy.md": "exception",
}

FOLDER_DOC_TYPE = {
    "manuals": "manual",
    "faqs": "faq",
    "policies": "policy",
}


@dataclass
class RawDocument:
    source: str
    doc_type: str
    topic: str
    text: str


@dataclass
class Chunk:
    chunk_id: str
    source: str
    doc_type: str
    topic: str
    section: str
    text: str


def load_knowledge(directory: Path) -> list[RawDocument]:
    if not directory.exists():
        raise FileNotFoundError(f"Knowledge directory does not exist: {directory}")
    documents: list[RawDocument] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        suffix = path.suffix.lower()
        if suffix not in {".md", ".txt", ".pdf"}:
            continue
        doc_type = FOLDER_DOC_TYPE.get(path.parent.name, "document")
        topic = TOPIC_BY_FILE.get(path.name, doc_type)
        text = _read_file(path)
        if text.strip():
            documents.append(
                RawDocument(source=path.name, doc_type=doc_type, topic=topic, text=text)
            )
    return documents


def _read_file(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return _read_pdf(path)
    return path.read_text(encoding="utf-8")


def _read_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("pypdf is required to ingest PDF knowledge files") from exc
    reader = PdfReader(str(path))
    pages: list[str] = []
    for index, page in enumerate(reader.pages, start=1):
        extracted = page.extract_text() or ""
        if extracted.strip():
            pages.append(f"## page {index}\n{extracted.strip()}")
    return "\n\n".join(pages)


def chunk_document(document: RawDocument, max_chars: int = 900, overlap: int = 120) -> list[Chunk]:
    sections = _split_sections(document.text)
    chunks: list[Chunk] = []
    for title, body in sections:
        number = _SECTION_NO.match(title)
        section = number.group(1) if number else title[:80]
        start = 0
        piece_index = 0
        body = body.strip()
        if not body:
            continue
        while start < len(body):
            piece = body[start : start + max_chars].strip()
            if piece:
                suffix = "" if piece_index == 0 else f"-{piece_index}"
                chunks.append(
                    Chunk(
                        chunk_id=f"{document.source}:{section}{suffix}:{len(chunks)}",
                        source=document.source,
                        doc_type=document.doc_type,
                        topic=document.topic,
                        section=section,
                        text=piece,
                    )
                )
            if start + max_chars >= len(body):
                break
            start += max(1, max_chars - overlap)
            piece_index += 1
    return chunks


def _split_sections(text: str) -> list[tuple[str, str]]:
    current_title = "Introduction"
    current: list[str] = []
    sections: list[tuple[str, list[str]]] = []
    for line in text.splitlines():
        match = _HEADING.match(line)
        if match:
            sections.append((current_title, current))
            current_title = match.group(2).strip()
            current = [line]
        else:
            current.append(line)
    sections.append((current_title, current))
    rendered = []
    for title, lines in sections:
        body = "\n".join(lines).strip()
        if body:
            rendered.append((title, body))
    return rendered or [("Introduction", text.strip())]
