"""Parallel vector + keyword retrieval over the `documents` table, fused
with Reciprocal Rank Fusion.

Both search functions take an optional `filters` dict of exact-match
metadata constraints, translated to a single `metadata @> :filter` JSONB
containment check — cheap because of the GIN index on `metadata` created in
Task 3's ensure_schema.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from langchain_core.embeddings import Embeddings
from sqlalchemy import Engine, text

from src.common.models import SearchResult
from src.common.utils import to_vector_literal

_SOURCE_ALIASES = {
    "sec": "sec_filing",
    "edgar": "sec_filing",
    "sec edgar": "sec_filing",
    "sec_filing": "sec_filing",
    "10-k": "sec_filing",
    "cfpb": "cfr_regulation",
    "ecfr": "cfr_regulation",
    "cfr": "cfr_regulation",
    "cfr_regulation": "cfr_regulation",
    "ecfr (electronic code of federal regulations)": "cfr_regulation",
}


def build_metadata_filter(filter_source: str | None) -> dict[str, Any]:
    """Turn the API's `source` filter field into an exact-match metadata
    dict. Recognized source aliases (e.g. "cfpb" -> cfr_regulation, since
    stored rows say doc_type="cfr_regulation", not "cfpb") map to
    `doc_type`; anything else is passed through as a literal `source` match
    rather than silently dropped.

    Company is deliberately *not* handled here: real stored values are
    things like "JPMORGAN CHASE & CO" or "Apple Inc.", so a company filter
    needs a case-insensitive partial match, which JSONB containment
    (`metadata @> :filter`) can't express. See the `company` parameter on
    vector_search/keyword_search/hybrid_search below.
    """
    filt: dict[str, Any] = {}
    if filter_source:
        key = filter_source.strip().lower()
        if key in _SOURCE_ALIASES:
            filt["doc_type"] = _SOURCE_ALIASES[key]
        else:
            filt["source"] = filter_source
    return filt


def _build_where(
    filters: dict[str, Any] | None,
    extra: str | None = None,
    *,
    company: str | None = None,
) -> tuple[str, dict[str, Any]]:
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if filters:
        clauses.append("metadata @> CAST(:filter_json AS jsonb)")
        params["filter_json"] = json.dumps(filters)
    if company:
        # Case-insensitive, substring match: "jpmorgan" should find
        # "JPMORGAN CHASE & CO". Bound as a parameter, never interpolated.
        clauses.append("lower(metadata->>'company') LIKE lower(:company_pattern)")
        params["company_pattern"] = f"%{company}%"
    if extra:
        clauses.append(extra)
    if not clauses:
        return "", params
    return "WHERE " + " AND ".join(clauses), params


def vector_search(
    engine: Engine,
    embeddings: Embeddings,
    query: str,
    *,
    top_k: int = 20,
    filters: dict[str, Any] | None = None,
    company: str | None = None,
) -> list[SearchResult]:
    query_vector = to_vector_literal(embeddings.embed_query(query))
    where_clause, params = _build_where(filters, company=company)
    params.update({"qvec": query_vector, "limit": top_k})
    stmt = text(
        f"""
        SELECT id, content, metadata, 1 - (embedding <=> CAST(:qvec AS vector)) AS score
        FROM documents
        {where_clause}
        ORDER BY embedding <=> CAST(:qvec AS vector)
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt, params).mappings().all()
    return [
        SearchResult(id=r["id"], content=r["content"], metadata=r["metadata"], score=float(r["score"]), rank=i + 1)
        for i, r in enumerate(rows)
    ]


def keyword_search(
    engine: Engine,
    query: str,
    *,
    top_k: int = 20,
    filters: dict[str, Any] | None = None,
    company: str | None = None,
) -> list[SearchResult]:
    where_clause, params = _build_where(
        filters, extra="tsv @@ websearch_to_tsquery('english', :query)", company=company
    )
    params.update({"query": query, "limit": top_k})
    stmt = text(
        f"""
        SELECT id, content, metadata, ts_rank_cd(tsv, websearch_to_tsquery('english', :query)) AS score
        FROM documents
        {where_clause}
        ORDER BY score DESC
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt, params).mappings().all()
    return [
        SearchResult(id=r["id"], content=r["content"], metadata=r["metadata"], score=float(r["score"]), rank=i + 1)
        for i, r in enumerate(rows)
    ]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[SearchResult]], *, k: int = 60, top_n: int = 15
) -> list[SearchResult]:
    scores: dict[str, float] = {}
    best: dict[str, SearchResult] = {}
    for results in result_lists:
        for r in results:
            scores[r.id] = scores.get(r.id, 0.0) + 1.0 / (k + r.rank)
            if r.id not in best or r.score > best[r.id].score:
                best[r.id] = r
    fused = sorted(best.values(), key=lambda r: scores[r.id], reverse=True)[:top_n]
    return [
        SearchResult(id=r.id, content=r.content, metadata=r.metadata, score=scores[r.id], rank=i + 1)
        for i, r in enumerate(fused)
    ]


def hybrid_search(
    engine: Engine,
    embeddings: Embeddings,
    query: str,
    *,
    top_k: int = 20,
    top_n: int = 15,
    filters: dict[str, Any] | None = None,
    company: str | None = None,
) -> list[SearchResult]:
    vector_results = vector_search(engine, embeddings, query, top_k=top_k, filters=filters, company=company)
    keyword_results = keyword_search(engine, query, top_k=top_k, filters=filters, company=company)
    return reciprocal_rank_fusion([vector_results, keyword_results], top_n=top_n)
