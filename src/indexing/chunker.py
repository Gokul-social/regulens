"""Legal-aware chunking for the two corpora in data/.

SEC filings are split first on "Item N." boundaries (10-K/10-Q/8-K item
structure), then, only where an item is still too large, by paragraph/
sentence via a recursive character splitter.

eCFR parts are processed one CFR section (or appendix) at a time; a section
that's still too large is split first on enumerated-clause boundaries
((a), (1), (i) ...), then recursively, so a clause is never cut mid-sentence
if it can be helped.

Both paths end in a recursive character splitter (`_recursive_split` for
SEC, `_recursive_split_ecfr` for eCFR), which guarantees every chunk is
<= target_chars. That matters: some real eCFR appendices run past 300,000
characters, far beyond what one embedding call accepts.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.common.models import Chunk

# SEC item labels appear in two real shapes: 10-K/10-Q style with a bare
# trailing period ("Item 1A.", "Item 7."), and 8-K style with a decimal
# sub-item where the period is part of the number itself and nothing
# follows it ("Item 2.02 Results of Operations...", "Item 9.01 Financial
# Statements..." -- no period directly after "2.02"/"9.01"). A regex that
# always required a literal trailing period truncated the 8-K case to
# "Item 2"/"Item 9" (matching only the decimal point inside the sub-item
# number). Requiring a following period OR whitespace/end-of-string
# (instead of always a period) handles both real shapes; verified against
# the real 8-K filings in data/sec.
_ITEM_TOKEN = r"Item\s+\d+(?:\.\d+)?[A-Z]?\.?(?=[\s.]|$)"
_ITEM_BOUNDARY_RE = re.compile(rf"\n(?={_ITEM_TOKEN})", re.IGNORECASE)
_ITEM_LABEL_RE = re.compile(rf"^(Item\s+\d+(?:\.\d+)?[A-Z]?)\.?(?=[\s.]|$)", re.IGNORECASE)
# eCFR clause-boundary separators, in priority order, passed to
# RecursiveCharacterTextSplitter with is_separator_regex=True. Letting the
# splitter itself see these (rather than pre-splitting on clause boundaries
# and recursively splitting each clause in isolation) is load-bearing: the
# splitter's merge-then-split algorithm combines adjacent small clauses
# back up toward target_chars. Verified against data/ecfr's largest real
# appendix (Supplement I to Part 1002, 323,997 chars unchunked): the naive
# split-then-recurse-per-clause approach produced 501 chunks with a
# 300-char median (94 chunks under 100 chars); this approach produces 126
# chunks with a 2743-char median and zero chunks over target_chars or
# under ~1400 chars.
_ECFR_SEPARATORS = [
    r"\n(?=\([a-z]{1,2}\))",
    r"\n(?=\(\d{1,3}\))",
    r"\n(?=\([ivxlcdm]+\))",
    "\n\n",
    "\n",
    ". ",
    " ",
    "",
]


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


def _recursive_split_ecfr(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text] if text.strip() else []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chars,
        chunk_overlap=min(overlap_chars, target_chars // 2),
        separators=_ECFR_SEPARATORS,
        is_separator_regex=True,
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
        # Defense-in-depth: eCFR's hierarchy_metadata (source of `citation`)
        # has been observed missing entirely for a full-title fetch (see
        # scrapers/ecfr_scraper.py's fallback_hierarchy). The scraper now
        # backfills it, but fall back here too so a chunk's citation is
        # never silently null even if a future upstream gap slips through.
        citation = section.get("citation") or f"{pm['cfr_title']} CFR {section['id']}"
        section_metadata = {
            **base_metadata,
            "citation": citation,
            "section_id": section.get("id"),
            "heading": section.get("heading"),
            "subpart": (section.get("subpart") or {}).get("heading"),
            "source_url": section.get("url"),
            "source_citation": section.get("source_citation"),
        }
        text = section["text"]
        if not text.strip():
            continue
        for sub_text in _recursive_split_ecfr(text, target_chars, overlap_chars):
            chunks.append(Chunk(text=sub_text, metadata={**section_metadata, "chunk_index": len(chunks)}))
    return chunks
