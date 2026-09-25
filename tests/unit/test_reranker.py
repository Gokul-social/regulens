import pytest

from src.common.models import SearchResult
from src.retrieval.reranker import CrossEncoderReranker

pytestmark = pytest.mark.integration  # downloads BAAI/bge-reranker-base on first run


@pytest.fixture(scope="module")
def reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker()


def _candidate(id_: str, content: str, rank: int) -> SearchResult:
    return SearchResult(id=id_, content=content, metadata={"citation": f"12 CFR {id_}"}, score=0.5, rank=rank)


def test_rerank_orders_by_relevance_to_the_query(reranker):
    candidates = [
        _candidate("9999.1", "The sky is blue and the weather is warm today.", 1),
        _candidate("1002.9", "A creditor must send a written notice of adverse action within 30 days.", 2),
        _candidate("9999.2", "Recipes for baking sourdough bread at home.", 3),
    ]

    ranked = reranker.rerank("What is the deadline for an adverse action notice?", candidates, top_n=5)

    assert ranked[0].id == "1002.9"
    assert ranked[0].citation == "12 CFR 1002.9"
    assert all(isinstance(r.relevance_score, float) for r in ranked)


def test_rerank_respects_top_n(reranker):
    candidates = [_candidate(str(i), f"Document number {i} about credit regulation.", i) for i in range(1, 11)]
    ranked = reranker.rerank("credit regulation", candidates, top_n=3)
    assert len(ranked) == 3


def test_rerank_handles_empty_candidates(reranker):
    assert reranker.rerank("anything", [], top_n=5) == []
