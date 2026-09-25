"""Data types shared by the indexing, retrieval, and API layers.

Kept in one module (rather than one per layer) because these types flow
across layer boundaries constantly (a Chunk becomes an EmbeddedChunk becomes
a row; a SearchResult becomes a RankedResult becomes a SourceItem) and a
single source of truth avoids the layers drifting out of sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """One embeddable unit produced by the chunker, before embedding."""

    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class EmbeddedChunk:
    """A Chunk plus its embedding vector and a stable dedupe key."""

    text: str
    metadata: dict[str, Any]
    embedding: list[float]
    content_hash: str


@dataclass
class IngestStats:
    """Outcome of one ingestion run, returned up through the call chain so
    a CLI or test can assert on exactly what happened."""

    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SearchResult:
    """One row returned by vector_search, keyword_search, or their RRF
    fusion, before cross-encoder reranking."""

    id: str
    content: str
    metadata: dict[str, Any]
    score: float
    rank: int


@dataclass(frozen=True)
class RankedResult:
    """One SearchResult after cross-encoder reranking, with a human-readable
    citation resolved so the API and eval suite never re-derive it."""

    id: str
    content: str
    metadata: dict[str, Any]
    relevance_score: float
    citation: str


def derive_citation(metadata: dict[str, Any]) -> str:
    """Best-effort human-readable citation for a chunk's metadata.

    eCFR chunks carry an exact citation string ("12 CFR 1002.2"). SEC chunks
    don't, so one is built from company/form/date. Anything else falls back
    to a heading or an explicit "unknown" marker — never a KeyError.
    """
    if metadata.get("citation"):
        return metadata["citation"]
    if metadata.get("company") and metadata.get("form"):
        date = metadata.get("filing_date") or metadata.get("date") or "undated"
        if metadata.get("item"):
            return f"{metadata['company']} {metadata['form']} {metadata['item']} ({date})"
        return f"{metadata['company']} {metadata['form']} ({date})"
    return metadata.get("heading") or metadata.get("title") or "Unknown source"
