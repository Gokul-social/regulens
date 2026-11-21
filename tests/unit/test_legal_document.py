import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.indexing.chunker import RERANKER_SAFE_CHARS, chunk_legal_document
from src.indexing.indexer import compute_content_hash
from src.legal.document import LegalDocument, load_legal_documents


def _doc_dict(**overrides) -> dict:
    base = {
        "doc_id": "test-doc",
        "title": "Test Act, Section 1",
        "text": "Placeholder legal text for tests.",
        "source_url": "https://example.test/doc",
        "issuer": "Parliament of India",
        "doc_type": "act",
        "notification_no": None,
        "issue_date": None,
        "effective_from": "2017-07-01",
        "effective_to": None,
        "jurisdiction": "central",
        "status": "final",
        "confidence": "secondary_only",
    }
    base.update(overrides)
    return base


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_load_rejects_bad_confidence(tmp_path: Path):
    _write(tmp_path / "india" / "bad.json", _doc_dict(confidence="maybe"))
    with pytest.raises(ValidationError):
        load_legal_documents(tmp_path)


def test_load_reads_nested_dirs(tmp_path: Path):
    _write(tmp_path / "india" / "a" / "one.json", _doc_dict(doc_id="one"))
    _write(tmp_path / "india" / "b" / "two.json", _doc_dict(doc_id="two"))
    docs = load_legal_documents(tmp_path)
    assert sorted(d.doc_id for d in docs) == ["one", "two"]


def test_load_returns_empty_when_india_dir_missing(tmp_path: Path):
    assert load_legal_documents(tmp_path) == []


def test_chunk_metadata_has_dates():
    doc = LegalDocument(**_doc_dict(notification_no="12/2017"))
    chunks = chunk_legal_document(doc)
    assert chunks
    meta = chunks[0].metadata
    assert meta["effective_from"] == "2017-07-01"
    assert meta["effective_to"] is None
    assert meta["status"] == "final"
    assert meta["chunk_index"] == 0
    assert "text" not in meta
    assert doc.title in meta["citation"]
    assert meta["citation"] == "Test Act, Section 1, 12/2017"


def test_chunk_splits_long_text_with_sequential_indexes():
    doc = LegalDocument(**_doc_dict(text=("Sentence about the rule. " * 400).strip()))
    chunks = chunk_legal_document(doc, target_chars=500, overlap_chars=50)
    assert len(chunks) > 1
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_same_text_new_effective_date_is_new_hash():
    old = chunk_legal_document(LegalDocument(**_doc_dict()))[0]
    old_again = chunk_legal_document(LegalDocument(**_doc_dict()))[0]
    new = chunk_legal_document(LegalDocument(**_doc_dict(effective_from="2024-04-01")))[0]
    assert old.text == new.text
    assert compute_content_hash(old.text, old.metadata) == compute_content_hash(old_again.text, old_again.metadata)
    assert compute_content_hash(old.text, old.metadata) != compute_content_hash(new.text, new.metadata)
    assert LegalDocument(**_doc_dict()).effective_from == date(2017, 7, 1)


def _section_doc(text: str, title: str = "Code on Wages 2019, Section 2: Definitions"):
    return LegalDocument(**_doc_dict(title=title, text=text))


def _definitions_text() -> str:
    return "\n".join(
        f'({n}) "term{n}" means a thing described at some length ' + "x" * 280
        for n in range(1, 61)
    )


def test_chunks_start_with_title_header():
    doc = _section_doc(_definitions_text())
    chunks = chunk_legal_document(doc)
    assert len(chunks) > 1
    assert all(c.text.startswith(f"{doc.title}\n") for c in chunks)


def test_no_chunk_exceeds_reranker_safe_chars():
    text = _definitions_text()
    assert len(text) > 20_000
    chunks = chunk_legal_document(_section_doc(text))
    assert max(len(c.text) for c in chunks) <= RERANKER_SAFE_CHARS


def test_no_chunk_exceeds_cap_with_long_title():
    doc = _section_doc(_definitions_text(), title="T" * 300)
    chunks = chunk_legal_document(doc, target_chars=5000)
    assert chunks
    assert all(len(c.text) <= RERANKER_SAFE_CHARS for c in chunks)
    assert all(c.text.startswith("T" * 300 + "\n") for c in chunks)


def test_split_prefers_clause_boundaries():
    doc = _section_doc(_definitions_text())
    chunks = chunk_legal_document(doc)
    header = f"{doc.title}\n"
    assert len(chunks) > 1
    for c in chunks[1:]:
        assert c.text[len(header):].startswith("(")


def test_short_section_single_chunk():
    doc = _section_doc("(1) Wages shall be paid on time.")
    chunks = chunk_legal_document(doc)
    assert len(chunks) == 1
    assert chunks[0].text == f"{doc.title}\n(1) Wages shall be paid on time."


def test_duplicate_doc_and_date_rejected(tmp_path: Path):
    _write(tmp_path / "india" / "a" / "one.json", _doc_dict(doc_id="same"))
    _write(tmp_path / "india" / "b" / "two.json", _doc_dict(doc_id="same"))
    with pytest.raises(ValueError) as exc:
        load_legal_documents(tmp_path)
    assert "one.json" in str(exc.value) and "two.json" in str(exc.value)


def test_same_doc_id_different_effective_date_allowed(tmp_path: Path):
    _write(tmp_path / "india" / "a.json", _doc_dict(doc_id="same"))
    _write(tmp_path / "india" / "b.json", _doc_dict(doc_id="same", effective_from="2020-01-01"))
    assert len(load_legal_documents(tmp_path)) == 2


def test_load_skips_sample_dir_unless_included(tmp_path: Path):
    _write(tmp_path / "india" / "sample" / "s.json", _doc_dict(doc_id="placeholder"))
    _write(tmp_path / "india" / "real" / "r.json", _doc_dict(doc_id="real"))
    assert [d.doc_id for d in load_legal_documents(tmp_path)] == ["real"]
    both = load_legal_documents(tmp_path, include_sample=True)
    assert sorted(d.doc_id for d in both) == ["placeholder", "real"]
