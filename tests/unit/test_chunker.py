import json
from pathlib import Path

import pytest

from src.indexing.chunker import chunk_ecfr_part, chunk_sec_filing
from src.indexing.indexer import compute_content_hash

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _make_sec_filing(text: str) -> dict:
    return {
        "source": "SEC EDGAR",
        "source_url": "https://www.sec.gov/Archives/edgar/data/320193/x.htm",
        "title": "Apple Inc. 10-K for period 2025-09-27",
        "date": "2025-10-31",
        "metadata": {
            "company": "Apple Inc.",
            "cik": "0000320193",
            "form": "10-K",
            "accession_number": "0000320193-25-000079",
            "filing_date": "2025-10-31",
            "report_date": "2025-09-27",
        },
        "text": text,
    }


def _make_ecfr_part(sections: list[dict]) -> dict:
    return {
        "source": "eCFR (Electronic Code of Federal Regulations)",
        "source_url": "https://www.ecfr.gov/on/2026-09-22/title-12/part-1002",
        "title": "PART 1002—EQUAL CREDIT OPPORTUNITY ACT (REGULATION B)",
        "date": "2026-09-22",
        "metadata": {
            "cfr_title": 12,
            "part": "1002",
            "authority": "Authority: 12 U.S.C. 5512, 5581.",
        },
        "sections": sections,
    }


def test_chunk_sec_filing_splits_on_item_boundaries_and_preserves_metadata():
    text = (
        "Item 1. Business\nApple designs consumer electronics.\n"
        "Item 1A. Risk Factors\nCompetition could harm results.\n"
        "Item 7. Management's Discussion\nRevenue grew year over year.\n"
    )
    chunks = chunk_sec_filing(_make_sec_filing(text))

    items_seen = {c.metadata["item"] for c in chunks}
    assert items_seen == {"Item 1", "Item 1A", "Item 7"}

    first = chunks[0]
    assert first.metadata["doc_type"] == "sec_filing"
    assert first.metadata["company"] == "Apple Inc."
    assert first.metadata["form"] == "10-K"
    assert first.metadata["filing_date"] == "2025-10-31"
    assert first.metadata["accession_number"] == "0000320193-25-000079"
    assert first.metadata["source_url"].startswith("https://www.sec.gov")
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_chunk_sec_filing_preserves_sub_item_numbers_like_8k_item_2_02():
    # Real 8-K item headers (verified against data/sec/.../8-K_*.json) have no
    # period directly after the decimal sub-item number -- the period that
    # follows "2.02"/"9.01" is part of the number itself, e.g.
    # "Item 2.02 Results of Operations and Financial Condition".
    text = (
        "Item 2.02 Results of Operations and Financial Condition\n"
        "On October 30, 2025, the Company issued a press release.\n"
        "Item 9.01 Financial Statements and Exhibits\n"
        "See Exhibit 99.1.\n"
    )
    chunks = chunk_sec_filing(_make_sec_filing(text))

    items_seen = {c.metadata["item"] for c in chunks}
    assert items_seen == {"Item 2.02", "Item 9.01"}
    # The old regex truncated "Item 2.02" to "Item 2" -- guard against that regression.
    assert "Item 2" not in items_seen
    assert "Item 9" not in items_seen


def test_chunk_sec_filing_recursively_splits_an_oversized_item():
    long_paragraph = ("The Company faces risks related to competition. " * 300).strip()
    text = f"Item 1A. Risk Factors\n{long_paragraph}\n"
    chunks = chunk_sec_filing(_make_sec_filing(text), target_chars=1000, overlap_chars=100)

    assert len(chunks) > 1
    assert all(len(c.text) <= 1000 for c in chunks)
    assert all(c.metadata["item"] == "Item 1A" for c in chunks)


def test_chunk_ecfr_part_processes_at_section_granularity():
    sections = [
        {
            "id": "1002.1",
            "citation": "12 CFR 1002.1",
            "heading": "§ 1002.1 Authority, scope and purpose.",
            "subpart": {"id": "A", "heading": "Subpart A—General"},
            "url": "https://www.ecfr.gov/on/2026-09-22/title-12/section-1002.1",
            "source_citation": "[76 FR 79445, Dec. 21, 2011]",
            "text": "This part is issued pursuant to the Equal Credit Opportunity Act.",
        },
        {
            "id": "1002.2",
            "citation": "12 CFR 1002.2",
            "heading": "§ 1002.2 Definitions.",
            "subpart": {"id": "A", "heading": "Subpart A—General"},
            "url": "https://www.ecfr.gov/on/2026-09-22/title-12/section-1002.2",
            "source_citation": None,
            "text": "(a) Account means an extension of credit. (b) Act means the statute.",
        },
    ]
    chunks = chunk_ecfr_part(_make_ecfr_part(sections))

    citations = {c.metadata["citation"] for c in chunks}
    assert citations == {"12 CFR 1002.1", "12 CFR 1002.2"}
    for c in chunks:
        assert c.metadata["doc_type"] == "cfr_regulation"
        assert c.metadata["part"] == "1002"
        assert c.metadata["part_title"].startswith("PART 1002")
        assert c.metadata["subpart"] == "Subpart A—General"


def test_chunk_ecfr_part_recursively_splits_an_oversized_section_on_clause_boundaries():
    clauses = "\n".join(f"({chr(97 + i)}) Clause number {i} of the section. " * 20 for i in range(10))
    sections = [
        {
            "id": "1002.2",
            "citation": "12 CFR 1002.2",
            "heading": "§ 1002.2 Definitions.",
            "subpart": None,
            "url": "https://www.ecfr.gov/on/2026-09-22/title-12/section-1002.2",
            "source_citation": None,
            "text": clauses,
        }
    ]
    chunks = chunk_ecfr_part(_make_ecfr_part(sections), target_chars=800, overlap_chars=80)

    assert len(chunks) > 1
    assert all(len(c.text) <= 800 for c in chunks)
    assert all(c.metadata["citation"] == "12 CFR 1002.2" for c in chunks)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="data/ not present in this checkout")
def test_every_chunk_from_real_scraped_data_respects_target_chars():
    target = 3000
    oversized: list[str] = []
    ecfr_chunk_sizes: list[int] = []

    for path in sorted((DATA_DIR / "sec").glob("*/*.json"))[:5]:
        filing = json.loads(path.read_text())
        for chunk in chunk_sec_filing(filing, target_chars=target):
            if len(chunk.text) > target:
                oversized.append(f"{path.name}:{chunk.metadata['chunk_index']}")

    ecfr_dates = sorted((DATA_DIR / "ecfr" / "title-12").glob("*"))
    if ecfr_dates:
        for path in sorted(ecfr_dates[-1].glob("part-*.json"))[:20]:
            part = json.loads(path.read_text())
            for chunk in chunk_ecfr_part(part, target_chars=target):
                ecfr_chunk_sizes.append(len(chunk.text))
                if len(chunk.text) > target:
                    oversized.append(f"{path.name}:{chunk.metadata['chunk_index']}")

    assert oversized == [], f"{len(oversized)} chunks exceeded {target} chars: {oversized[:10]}"

    # Verify eCFR chunk-size distribution is reasonable (no regression to small-clause problem).
    # Median should be ~half of target_chars to avoid pathological fragmentation.
    if ecfr_chunk_sizes:
        sorted_sizes = sorted(ecfr_chunk_sizes)
        median_size = sorted_sizes[len(sorted_sizes) // 2]
        assert median_size >= 1500, (
            f"eCFR median chunk size {median_size} is too small; "
            f"suggests clause-boundary splitting without remerge regression"
        )


@pytest.mark.skipif(not DATA_DIR.exists(), reason="data/ not present in this checkout")
def test_real_ecfr_corpus_has_non_null_citations_and_no_hash_collisions():
    """Regression guard for the eCFR hierarchy_metadata gap (see
    scrapers/ecfr_scraper.py's fallback_hierarchy): a full-title fetch omits
    hierarchy_metadata entirely, which used to leave citation/source_url
    null for every eCFR chunk and collapse compute_content_hash's key to
    just (text, chunk_index) -- letting distinct regulations at the same
    chunk position silently overwrite each other on ingest.
    """
    ecfr_dates = sorted((DATA_DIR / "ecfr" / "title-12").glob("*"))
    assert ecfr_dates, "no eCFR snapshot directories found under data/ecfr/title-12"
    latest = ecfr_dates[-1]

    all_chunks = []
    for path in sorted(latest.glob("part-*.json")):
        part = json.loads(path.read_text())
        all_chunks.extend(chunk_ecfr_part(part))

    assert all_chunks, f"no chunks produced from {latest}"

    missing_citation = [
        f"{c.metadata.get('part')}:{c.metadata.get('section_id')}"
        for c in all_chunks
        if not c.metadata.get("citation")
    ]
    assert missing_citation == [], (
        f"{len(missing_citation)} eCFR chunks have a null/empty citation: {missing_citation[:10]}"
    )

    hashes = [compute_content_hash(c.text, c.metadata) for c in all_chunks]
    assert len(hashes) == len(set(hashes)), (
        f"{len(hashes) - len(set(hashes))} duplicate content_hash values across "
        f"{len(hashes)} real eCFR chunks (hash key collapsed / collided)"
    )
