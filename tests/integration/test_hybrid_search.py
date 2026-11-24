from datetime import date

import pytest

from src.common.models import Chunk
from src.indexing.indexer import embed_chunks, upsert_chunks
from src.retrieval.hybrid_search import hybrid_search, keyword_search, vector_search
from tests.conftest import requires_postgres
from tests.fakes import FakeEmbeddings

pytestmark = [pytest.mark.integration, requires_postgres]


def _meta(citation, doc_type="act", effective_from="2017-07-01", effective_to=None,
          status="final", confidence="verified_primary"):
    return {
        "citation": citation,
        "doc_type": doc_type,
        "effective_from": effective_from,
        "effective_to": effective_to,
        "status": status,
        "confidence": confidence,
        "source_url": "https://example.test/law",
    }


@pytest.fixture()
def seeded_engine(pg_engine):
    chunks = [
        Chunk(
            text="Registration is compulsory for a supplier whose aggregate turnover exceeds the threshold.",
            metadata=_meta("Section 22, CGST Act 2017", doc_type="act"),
        ),
        Chunk(
            text="Input tax credit is available on goods used in the course of business.",
            metadata=_meta("Section 16, CGST Act 2017", doc_type="act"),
        ),
        Chunk(
            text="Registration threshold for suppliers of goods is notified by the Central Government.",
            metadata=_meta("Notification 10/2019-Central Tax", doc_type="notification", effective_from="2019-04-01"),
        ),
    ]
    embedded = embed_chunks(chunks, FakeEmbeddings())
    upsert_chunks(pg_engine, embedded)
    return pg_engine


@pytest.fixture()
def dated_engine(pg_engine):
    chunks = [
        Chunk(text="Threshold rule original.", metadata=_meta("Rule A")),
        Chunk(text="Threshold rule amended.", metadata=_meta("Rule B", effective_from="2025-09-22")),
        Chunk(text="Threshold rule superseded.", metadata=_meta("Rule C", effective_to="2025-09-21")),
        Chunk(text="Threshold rule repealed.", metadata=_meta("Rule D", status="repealed")),
    ]
    upsert_chunks(pg_engine, embed_chunks(chunks, FakeEmbeddings()))
    return pg_engine


def _citations(results):
    return {r.metadata["citation"] for r in results}


def test_keyword_search_finds_exact_phrase_matches(seeded_engine):
    results = keyword_search(seeded_engine, "registration threshold", top_k=10)
    assert len(results) >= 1
    assert any("registration" in r.content.lower() for r in results)


def test_vector_search_returns_results_ordered_by_score(seeded_engine):
    results = vector_search(seeded_engine, FakeEmbeddings(), "registration", top_k=10)
    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_keyword_search_respects_metadata_filter(seeded_engine):
    results = keyword_search(
        seeded_engine, "credit", top_k=10, filters={"doc_type": "act"}
    )
    assert len(results) == 1
    assert results[0].metadata["citation"] == "Section 16, CGST Act 2017"


def test_hybrid_search_fuses_vector_and_keyword_results(seeded_engine):
    results = hybrid_search(seeded_engine, FakeEmbeddings(), "registration", top_k=10, top_n=5)
    assert 1 <= len(results) <= 5
    assert all(isinstance(r.score, float) for r in results)


def test_as_of_excludes_future_and_expired(dated_engine):
    for search in (
        lambda d: keyword_search(dated_engine, "threshold rule", top_k=10, as_of=d),
        lambda d: vector_search(dated_engine, FakeEmbeddings(), "threshold rule", top_k=10, as_of=d),
        lambda d: hybrid_search(dated_engine, FakeEmbeddings(), "threshold rule", top_k=10, top_n=10, as_of=d),
    ):
        assert _citations(search(date(2025, 1, 1))) == {"Rule A", "Rule C"}
        assert _citations(search(date(2026, 1, 1))) == {"Rule A", "Rule B"}


def test_repealed_never_returned(dated_engine):
    for d in (date(2018, 1, 1), date(2025, 1, 1), date(2026, 1, 1)):
        assert "Rule D" not in _citations(
            hybrid_search(dated_engine, FakeEmbeddings(), "threshold rule", top_k=10, top_n=10, as_of=d)
        )


def test_no_as_of_applies_no_date_filter(dated_engine):
    results = keyword_search(dated_engine, "threshold rule", top_k=10)
    assert _citations(results) == {"Rule A", "Rule B", "Rule C", "Rule D"}
