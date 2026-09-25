from src.common.models import SearchResult
from src.retrieval.hybrid_search import build_metadata_filter, reciprocal_rank_fusion


def _result(id_: str, rank: int, score: float) -> SearchResult:
    return SearchResult(id=id_, content=f"content-{id_}", metadata={}, score=score, rank=rank)


def test_reciprocal_rank_fusion_favors_documents_ranked_highly_in_both_lists():
    vector_list = [_result("a", 1, 0.9), _result("b", 2, 0.8), _result("c", 3, 0.7)]
    keyword_list = [_result("b", 1, 5.0), _result("a", 2, 4.0), _result("d", 3, 3.0)]

    fused = reciprocal_rank_fusion([vector_list, keyword_list], k=60, top_n=15)

    fused_ids = [r.id for r in fused]
    assert fused_ids[0] in {"a", "b"}  # both appear near the top of both lists
    assert set(fused_ids) == {"a", "b", "c", "d"}
    assert [r.rank for r in fused] == list(range(1, len(fused) + 1))


def test_reciprocal_rank_fusion_respects_top_n():
    lists = [[_result(str(i), i, 1.0 / i) for i in range(1, 21)]]
    fused = reciprocal_rank_fusion(lists, top_n=5)
    assert len(fused) == 5


def test_build_metadata_filter_normalizes_source_aliases():
    assert build_metadata_filter("cfpb") == {"doc_type": "cfr_regulation"}
    assert build_metadata_filter("SEC") == {"doc_type": "sec_filing"}
    assert build_metadata_filter(None) == {}


def test_build_metadata_filter_passes_through_unrecognized_source_literally():
    assert build_metadata_filter("eCFR (Electronic Code of Federal Regulations)") == {
        "doc_type": "cfr_regulation"
    }
    assert build_metadata_filter("something-unmapped") == {"source": "something-unmapped"}


def test_build_metadata_filter_no_longer_handles_company():
    # Company filtering moved to a dedicated case-insensitive SQL clause
    # (see hybrid_search's `company` parameter and _build_where) because
    # real stored values ("JPMORGAN CHASE & CO") don't exact-match a
    # user-friendly filter ("JPMorgan"), which is all JSONB containment
    # can express. build_metadata_filter's output must never carry a
    # "company" key -- any caller wiring it straight into `filters=` would
    # silently fall back to a broken exact/case-sensitive match.
    assert "company" not in build_metadata_filter("cfpb")
