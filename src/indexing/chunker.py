"""Chunking helpers for the legal-document corpus.

`_recursive_split` is the shared character splitter: it guarantees every
piece is <= target_chars, preferring paragraph, line, then sentence
boundaries. Document-format-specific chunkers build on it.
"""

from __future__ import annotations

import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.common.models import Chunk
from src.legal.document import LegalDocument

# ~450 English tokens: with a question it stays under bge-reranker-base's 512.
RERANKER_SAFE_CHARS = 1800

# A new clause starts at a line beginning (1), (a), (i), Explanation or Proviso.
_CLAUSE_START = re.compile(r"(?m)^(?=\(\w{1,4}\)|Explanation|Proviso|Provided that)")


def _recursive_split(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text] if text.strip() else []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chars,
        chunk_overlap=min(overlap_chars, target_chars // 2),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [p for p in splitter.split_text(text) if p.strip()]


def _split_clauses(body: str, budget: int, overlap_chars: int) -> list[str]:
    """Pack whole clauses into pieces of at most `budget` chars. A clause that
    alone exceeds the budget is split by `_recursive_split`."""
    pieces: list[str] = []
    current = ""
    for clause in _CLAUSE_START.split(body):
        if not clause.strip():
            continue
        if len(clause) > budget:
            if current.strip():
                pieces.append(current)
                current = ""
            pieces.extend(_recursive_split(clause, budget, overlap_chars))
        elif current and len(current) + len(clause) > budget:
            pieces.append(current)
            current = clause
        else:
            current += clause
    if current.strip():
        pieces.append(current)
    return [p.strip() for p in pieces if p.strip()]


def chunk_legal_document(
    doc: LegalDocument, target_chars: int = 1500, overlap_chars: int = 150
) -> list[Chunk]:
    """Split a legal document into chunks sized for the reranker. Every chunk
    starts with the title header line and is at most RERANKER_SAFE_CHARS long
    in total. Splits prefer clause boundaries. Every chunk carries all the
    document's fields except `text` (dates as ISO strings), plus its position
    and a human-readable citation."""
    base = doc.model_dump(mode="json", exclude={"text"})
    citation = doc.title + (f", {doc.notification_no}" if doc.notification_no else "")
    header = f"{doc.title[: RERANKER_SAFE_CHARS // 2]}\n"
    budget = min(target_chars, RERANKER_SAFE_CHARS - len(header))
    pieces = _split_clauses(doc.text, budget, overlap_chars)
    return [
        Chunk(
            text=header + piece,
            metadata={**base, "chunk_index": i, "citation": citation},
        )
        for i, piece in enumerate(pieces)
    ]
