from src.common.utils import batched, to_vector_literal


def test_batched_yields_lists_of_at_most_size_items():
    assert list(batched(range(5), 2)) == [[0, 1], [2, 3], [4]]


def test_batched_on_empty_input_yields_nothing():
    assert list(batched([], 3)) == []


def test_to_vector_literal_renders_pgvector_text_form():
    assert to_vector_literal([0.5, 1.0]) == "[0.50000000,1.00000000]"
