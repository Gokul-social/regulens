"""Chunking helpers for the legal-document corpus.

`_recursive_split` is the shared character splitter: it guarantees every
piece is <= target_chars, preferring paragraph, line, then sentence
boundaries. Document-format-specific chunkers build on it.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.common.models import Chunk
from src.legal.document import LegalDocument


def _recursive_split(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text] if text.strip() else []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chars,
        chunk_overlap=min(overlap_chars, target_chars // 2),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [p for p in splitter.split_text(text) if p.strip()]


def chunk_legal_document(
    doc: LegalDocument, target_chars: int = 3000, overlap_chars: int = 200
) -> list[Chunk]:
    """Split a legal document into chunks. Every chunk carries all the
    document's fields except `text` (dates as ISO strings), plus its
    position and a human-readable citation."""
    base = doc.model_dump(mode="json", exclude={"text"})
    citation = doc.title + (f", {doc.notification_no}" if doc.notification_no else "")
    return [
        Chunk(text=piece, metadata={**base, "chunk_index": i, "citation": citation})
        for i, piece in enumerate(_recursive_split(doc.text, target_chars, overlap_chars))
    ]
