"""Chunking helpers for the legal-document corpus.

`_recursive_split` is the shared character splitter: it guarantees every
piece is <= target_chars, preferring paragraph, line, then sentence
boundaries. Document-format-specific chunkers build on it.
"""

from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter


def _recursive_split(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text] if text.strip() else []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chars,
        chunk_overlap=min(overlap_chars, target_chars // 2),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [p for p in splitter.split_text(text) if p.strip()]
