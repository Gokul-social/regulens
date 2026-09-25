"""Pydantic request/response models for the FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    citation: str
    excerpt: str
    source_url: str | None
    relevance_score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    filter_source: str | None = None
    filter_company: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    latency_seconds: float


class HealthResponse(BaseModel):
    status: str
    database: bool
    embeddings: bool
