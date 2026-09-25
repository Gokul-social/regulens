from src.common.models import derive_citation


def test_derive_citation_prefers_cfr_citation():
    metadata = {"citation": "12 CFR 1002.2", "heading": "§ 1002.2 Definitions."}
    assert derive_citation(metadata) == "12 CFR 1002.2"


def test_derive_citation_builds_sec_citation_from_company_and_form():
    metadata = {"company": "Apple Inc.", "form": "10-K", "filing_date": "2025-10-31"}
    assert derive_citation(metadata) == "Apple Inc. 10-K (2025-10-31)"


def test_derive_citation_includes_item_when_present():
    metadata = {
        "company": "Apple Inc.",
        "form": "8-K",
        "filing_date": "2025-10-31",
        "item": "Item 2.02",
    }
    assert derive_citation(metadata) == "Apple Inc. 8-K Item 2.02 (2025-10-31)"


def test_derive_citation_falls_back_to_heading_then_unknown():
    assert derive_citation({"heading": "Some Heading"}) == "Some Heading"
    assert derive_citation({}) == "Unknown source"
