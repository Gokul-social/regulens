"""The default ranker keeps hybrid (RRF) order: on the 52-question realistic
benchmark plain hybrid scored MRR 0.937 vs 0.746 with the cross-encoder."""

from src.common.models import SearchResult
from src.config import Settings
from src.retrieval.reranker import FusionOrderRanker, build_reranker


def _c(id_: str, score: float, rank: int, meta=None) -> SearchResult:
    return SearchResult(id=id_, content=f"body {id_}", metadata=meta or {"citation": f"CGST s.{id_}"}, score=score, rank=rank)


def test_keeps_fusion_order_and_truncates():
    cands = [_c("16", 0.03, 1), _c("9", 0.02, 2), _c("2", 0.01, 3)]
    ranked = FusionOrderRanker().rerank("q", cands, top_n=2)
    assert [r.id for r in ranked] == ["16", "9"]
    assert [r.citation for r in ranked] == ["CGST s.16", "CGST s.9"]
    assert ranked[0].relevance_score == 0.03
    assert ranked[0].metadata == {"citation": "CGST s.16"}


def test_empty_and_missing_citation():
    assert FusionOrderRanker().rerank("q", [], top_n=5) == []
    assert FusionOrderRanker().rerank("q", [_c("x", 0.1, 1, meta={"title": "T"})])[0].citation == "T"


def test_rerank_disabled_by_default_never_loads_model():
    assert Settings().rerank_enabled is False
    assert isinstance(build_reranker(Settings(rerank_enabled=False)), FusionOrderRanker)
