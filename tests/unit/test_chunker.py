from src.indexing.chunker import _recursive_split


def test_recursive_split_returns_text_unchanged_when_under_target():
    assert _recursive_split("A short clause.", 1000, 100) == ["A short clause."]


def test_recursive_split_returns_nothing_for_blank_text():
    assert _recursive_split("   \n ", 1000, 100) == []


def test_recursive_split_keeps_every_piece_within_target_chars():
    text = ("The registered person shall furnish the return. " * 300).strip()
    pieces = _recursive_split(text, 1000, 100)
    assert len(pieces) > 1
    assert all(0 < len(p) <= 1000 for p in pieces)


def test_recursive_split_prefers_paragraph_boundaries():
    paragraphs = ["Paragraph %d. " % i + "word " * 40 for i in range(6)]
    pieces = _recursive_split("\n\n".join(paragraphs), 500, 0)
    assert all(p.startswith("Paragraph") for p in pieces)
