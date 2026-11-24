"""Pydantic request/response models for the FastAPI service."""

from __future__ import annotations

from datetime import date

from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    citation: str
    excerpt: str
    source_url: str | None
    relevance_score: float
    effective_from: str | None = None
    status: str | None = None
    confidence: str | None = None


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    as_of: date | None = None
    filter_doc_type: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    latency_seconds: float


class HealthResponse(BaseModel):
    status: str
    database: bool
    embeddings: bool
