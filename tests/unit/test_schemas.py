import pytest
from pydantic import ValidationError

from src.api.schemas import HealthResponse, QueryRequest, QueryResponse, SourceItem


def test_query_request_requires_only_question():
    req = QueryRequest(question="What is Regulation B?")
    assert req.filter_doc_type is None
    assert req.as_of is None


def test_query_request_ignores_removed_filter_company_field():
    req = QueryRequest(question="What is GST?", filter_company="acme")
    assert not hasattr(req, "filter_company")


def test_query_request_rejects_missing_question():
    with pytest.raises(ValidationError):
        QueryRequest()


def test_query_response_round_trips_sources():
    resp = QueryResponse(
        answer="Regulation B implements the Equal Credit Opportunity Act.",
        sources=[SourceItem(citation="12 CFR 1002.1", excerpt="...", source_url=None, relevance_score=0.9)],
        latency_seconds=0.42,
    )
    assert resp.sources[0].citation == "12 CFR 1002.1"
    assert resp.model_dump()["latency_seconds"] == 0.42


def test_health_response_reports_each_dependency_independently():
    resp = HealthResponse(status="degraded", database=True, embeddings=False)
    assert resp.database is True
    assert resp.embeddings is False
