from src.common.models import derive_citation


def test_derive_citation_prefers_explicit_citation():
    metadata = {"citation": "12 CFR 1002.2", "heading": "§ 1002.2 Definitions."}
    assert derive_citation(metadata) == "12 CFR 1002.2"


def test_derive_citation_falls_back_to_heading_then_unknown():
    assert derive_citation({"heading": "Some Heading"}) == "Some Heading"
    assert derive_citation({"title": "Some Title"}) == "Some Title"
    assert derive_citation({}) == "Unknown source"
