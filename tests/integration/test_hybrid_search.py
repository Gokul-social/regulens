import pytest

from src.common.models import Chunk
from src.indexing.indexer import embed_chunks, upsert_chunks
from src.retrieval.hybrid_search import hybrid_search, keyword_search, vector_search
from tests.conftest import requires_postgres
from tests.fakes import FakeEmbeddings

pytestmark = [pytest.mark.integration, requires_postgres]


@pytest.fixture()
def seeded_engine(pg_engine):
    chunks = [
        Chunk(
            text="Adverse action means a denial or revocation of credit under Regulation B.",
            metadata={"citation": "12 CFR 1002.2", "doc_type": "cfr_regulation"},
        ),
        Chunk(
            text="Apple's Services segment includes the App Store and Apple Music.",
            metadata={"doc_type": "sec_filing", "company": "Apple Inc.", "form": "10-K"},
        ),
        Chunk(
            text="A creditor must provide a written notice of adverse action within 30 days.",
            metadata={"citation": "12 CFR 1002.9", "doc_type": "cfr_regulation"},
        ),
    ]
    embedded = embed_chunks(chunks, FakeEmbeddings())
    upsert_chunks(pg_engine, embedded)
    return pg_engine


def test_keyword_search_finds_exact_phrase_matches(seeded_engine):
    results = keyword_search(seeded_engine, "adverse action notice", top_k=10)
    assert len(results) >= 1
    assert any("adverse action" in r.content.lower() for r in results)


def test_vector_search_returns_results_ordered_by_score(seeded_engine):
    results = vector_search(seeded_engine, FakeEmbeddings(), "adverse action", top_k=10)
    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_keyword_search_respects_metadata_filter(seeded_engine):
    results = keyword_search(
        seeded_engine, "Apple", top_k=10, filters={"doc_type": "sec_filing"}
    )
    assert len(results) == 1
    assert results[0].metadata["company"] == "Apple Inc."


def test_hybrid_search_fuses_vector_and_keyword_results(seeded_engine):
    results = hybrid_search(seeded_engine, FakeEmbeddings(), "adverse action", top_k=10, top_n=5)
    assert 1 <= len(results) <= 5
    assert all(isinstance(r.score, float) for r in results)


@pytest.fixture()
def company_seeded_engine(pg_engine):
    # Real stored company values are uppercase-and-suffixed like this, not
    # the friendly form a user is likely to type as a filter.
    chunks = [
        Chunk(
            text="JPMorgan Chase's consumer banking segment grew year over year.",
            metadata={"doc_type": "sec_filing", "company": "JPMORGAN CHASE & CO", "form": "10-K"},
        ),
        Chunk(
            text="Apple's Services segment includes the App Store and Apple Music.",
            metadata={"doc_type": "sec_filing", "company": "Apple Inc.", "form": "10-K"},
        ),
    ]
    embedded = embed_chunks(chunks, FakeEmbeddings())
    upsert_chunks(pg_engine, embedded)
    return pg_engine


def test_company_filter_is_case_insensitive_and_partial_match(company_seeded_engine):
    results = keyword_search(
        company_seeded_engine, "segment", top_k=10, company="jpmorgan"
    )
    assert len(results) == 1
    assert results[0].metadata["company"] == "JPMORGAN CHASE & CO"


def test_company_filter_via_vector_search_and_hybrid_search(company_seeded_engine):
    vector_results = vector_search(
        company_seeded_engine, FakeEmbeddings(), "segment", top_k=10, company="JPMorgan"
    )
    assert len(vector_results) == 1
    assert vector_results[0].metadata["company"] == "JPMORGAN CHASE & CO"

    hybrid_results = hybrid_search(
        company_seeded_engine, FakeEmbeddings(), "segment", top_k=10, top_n=5, company="jpmorgan"
    )
    assert len(hybrid_results) == 1
    assert hybrid_results[0].metadata["company"] == "JPMORGAN CHASE & CO"
