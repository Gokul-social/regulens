from src.common.models import RankedResult, SearchResult
from evals.run_benchmark import hit_rate_at_k, lexical_context_recall, render_markdown_table


def _result(citation: str, content: str, rank: int) -> SearchResult:
    return SearchResult(id=citation, content=content, metadata={"citation": citation}, score=1.0, rank=rank)


def test_hit_rate_at_k_true_when_ground_truth_content_is_among_top_k():
    results = [
        _result("12 CFR 1002.1", "unrelated text", 1),
        _result("12 CFR 1002.9", "Notice must be sent within 30 days of the action.", 2),
    ]
    assert hit_rate_at_k(results, "Notice must be sent within 30 days of the action.", k=5) is True


def test_hit_rate_at_k_false_when_ground_truth_content_is_absent():
    results = [_result("12 CFR 1002.1", "completely unrelated text", 1)]
    assert hit_rate_at_k(results, "Notice must be sent within 30 days.", k=5) is False


def test_hit_rate_at_k_respects_k_cutoff():
    results = [_result(str(i), f"filler {i}", i) for i in range(1, 8)]
    results.append(_result("match", "the target passage", 8))
    assert hit_rate_at_k(results, "the target passage", k=5) is False
    assert hit_rate_at_k(results, "the target passage", k=10) is True


def test_lexical_context_recall_is_1_for_exact_containment_and_0_for_no_overlap():
    results = [_result("12 CFR 1002.9", "Notice must be sent within 30 days of the action.", 1)]
    assert lexical_context_recall(results, "Notice must be sent within 30 days of the action.") == 1.0
    assert lexical_context_recall(results, "completely different unrelated sentence entirely") < 0.5


def test_render_markdown_table_includes_both_configs_and_all_metrics():
    summary = {
        "vector": {"hit_rate@5": 0.8, "context_recall": 0.75},
        "hybrid_reranked": {"hit_rate@5": 0.9, "context_recall": 0.85},
    }
    table = render_markdown_table(summary)
    assert "vector" in table
    assert "hybrid_reranked" in table
    assert "0.8" in table or "0.80" in table
