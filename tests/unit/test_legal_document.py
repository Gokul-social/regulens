import json
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.indexing.chunker import chunk_legal_document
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
