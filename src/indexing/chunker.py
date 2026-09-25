"""Legal-aware chunking for the two corpora in data/.

SEC filings are split first on "Item N." boundaries (10-K/10-Q/8-K item
structure), then, only where an item is still too large, by paragraph/
sentence via a recursive character splitter.

eCFR parts are processed one CFR section (or appendix) at a time; a section
that's still too large is split first on enumerated-clause boundaries
((a), (1), (i) ...), then recursively, so a clause is never cut mid-sentence
if it can be helped.

Both paths bottom out in `_recursive_split`, which guarantees every chunk is
<= target_chars — this is load-bearing: see the Review Focus item on
oversized eCFR appendices in the plan this file implements.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.common.models import Chunk

_ITEM_BOUNDARY_RE = re.compile(r"\n(?=Item\s+\d+[A-Z]?\.)", re.IGNORECASE)
_ITEM_LABEL_RE = re.compile(r"^(Item\s+\d+[A-Z]?)\.", re.IGNORECASE)
_CLAUSE_BOUNDARY_RE = re.compile(r"\n(?=\([a-z]{1,2}\)|\(\d{1,3}\)|\([ivxlcdm]+\))", re.IGNORECASE)


def _split_on_boundary(text: str, pattern: re.Pattern[str]) -> list[str]:
    parts = [p for p in pattern.split(text) if p.strip()]
    return parts or ([text] if text.strip() else [])


def _recursive_split(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text] if text.strip() else []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chars,
        chunk_overlap=min(overlap_chars, target_chars // 2),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [p for p in splitter.split_text(text) if p.strip()]


def _extract_item_label(item_text: str) -> str | None:
    match = _ITEM_LABEL_RE.match(item_text.strip())
    return match.group(1) if match else None


def chunk_sec_filing(
    filing: dict[str, Any], *, target_chars: int = 3000, overlap_chars: int = 300
) -> list[Chunk]:
    fm = filing["metadata"]
    base_metadata: dict[str, Any] = {
        "doc_type": "sec_filing",
        "source": filing.get("source", "SEC EDGAR"),
        "source_url": filing.get("source_url"),
        "title": filing.get("title"),
        "company": fm["company"],
        "form": fm["form"],
        "cik": fm["cik"],
        "accession_number": fm["accession_number"],
        "filing_date": fm["filing_date"],
        "report_date": fm.get("report_date"),
    }

    chunks: list[Chunk] = []
    for item_text in _split_on_boundary(filing["text"], _ITEM_BOUNDARY_RE):
        item_label = _extract_item_label(item_text)
        for sub_text in _recursive_split(item_text, target_chars, overlap_chars):
            metadata = {**base_metadata, "item": item_label, "chunk_index": len(chunks)}
            chunks.append(Chunk(text=sub_text, metadata=metadata))
    return chunks


def chunk_ecfr_part(
    part: dict[str, Any], *, target_chars: int = 3000, overlap_chars: int = 300
) -> list[Chunk]:
    pm = part["metadata"]
    base_metadata: dict[str, Any] = {
        "doc_type": "cfr_regulation",
        "source": part.get("source", "eCFR (Electronic Code of Federal Regulations)"),
        "part_title": part.get("title"),
        "part": pm["part"],
        "cfr_title": pm["cfr_title"],
        "authority": pm.get("authority"),
        "date": part.get("date"),
    }

    chunks: list[Chunk] = []
    for section in part["sections"]:
        section_metadata = {
            **base_metadata,
            "citation": section.get("citation"),
            "heading": section.get("heading"),
            "subpart": (section.get("subpart") or {}).get("heading"),
            "source_url": section.get("url"),
            "source_citation": section.get("source_citation"),
        }
        text = section["text"]
        if not text.strip():
            continue
        if len(text) <= target_chars:
            chunks.append(Chunk(text=text, metadata={**section_metadata, "chunk_index": len(chunks)}))
            continue
        for clause in _split_on_boundary(text, _CLAUSE_BOUNDARY_RE):
            for sub_text in _recursive_split(clause, target_chars, overlap_chars):
                chunks.append(
                    Chunk(text=sub_text, metadata={**section_metadata, "chunk_index": len(chunks)})
                )
    return chunks
