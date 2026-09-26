import json
from pathlib import Path

import pytest
from sqlalchemy import text

from src.common.models import Chunk
from src.indexing.indexer import compute_content_hash, embed_chunks, ensure_schema, ingest_directory, upsert_chunks
from tests.conftest import requires_postgres
from tests.fakes import FakeEmbeddings

pytestmark = [pytest.mark.integration, requires_postgres]


def test_ensure_schema_is_idempotent(pg_engine):
    ensure_schema(pg_engine)  # pg_engine fixture already called it once
    with pg_engine.connect() as conn:
        cols = conn.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'documents' ORDER BY column_name"
            )
        ).scalars().all()
    assert set(cols) >= {"id", "content", "metadata", "embedding", "content_hash", "tsv", "created_at"}


def test_content_hash_is_stable_and_input_sensitive():
    a = compute_content_hash("hello", {"chunk_index": 0})
    b = compute_content_hash("hello", {"chunk_index": 0})
    c = compute_content_hash("hello", {"chunk_index": 1})
    assert a == b
    assert a != c


def test_upsert_chunks_inserts_then_updates_in_place(pg_engine):
    chunks = [
        Chunk(text="Account means an extension of credit.", metadata={"citation": "12 CFR 1002.2", "chunk_index": 0}),
        Chunk(text="Adverse action has a specific meaning.", metadata={"citation": "12 CFR 1002.2", "chunk_index": 1}),
    ]
    embedded = embed_chunks(chunks, FakeEmbeddings())

    first_stats = upsert_chunks(pg_engine, embedded)
    assert first_stats.inserted == 2
    assert first_stats.updated == 0
    assert first_stats.errors == []

    with pg_engine.connect() as conn:
        count = conn.execute(text("SELECT count(*) FROM documents")).scalar_one()
    assert count == 2

    # Re-running ingestion of the *same* chunks must update, not duplicate.
    second_stats = upsert_chunks(pg_engine, embedded)
    assert second_stats.inserted == 0
    assert second_stats.updated == 2

    with pg_engine.connect() as conn:
        count = conn.execute(text("SELECT count(*) FROM documents")).scalar_one()
    assert count == 2


def test_upsert_chunks_populates_tsv_for_keyword_search(pg_engine):
    chunk = Chunk(text="Adverse action notice requirements.", metadata={"citation": "12 CFR 1002.9"})
    embedded = embed_chunks([chunk], FakeEmbeddings())
    upsert_chunks(pg_engine, embedded)

    with pg_engine.connect() as conn:
        row = conn.execute(
            text("SELECT id FROM documents WHERE tsv @@ websearch_to_tsquery('english', 'adverse action')")
        ).fetchone()
    assert row is not None


def _make_ecfr_part(part_id: str, section_id: str, text_: str) -> dict:
    return {
        "source": "eCFR (Electronic Code of Federal Regulations)",
        "source_url": f"https://www.ecfr.gov/on/2026-09-23/title-12/part-{part_id}",
        "title": f"PART {part_id}",
        "date": "2026-09-23",
        "metadata": {"cfr_title": 12, "part": part_id, "authority": None},
        "sections": [
            {
                "id": section_id,
                "citation": f"12 CFR {section_id}",
                "heading": f"§ {section_id}",
                "subpart": None,
                "url": f"https://www.ecfr.gov/on/2026-09-23/title-12/section-{section_id}",
                "source_citation": None,
                "text": text_,
            }
        ],
    }


def test_ingest_directory_only_ingests_the_latest_ecfr_snapshot(tmp_path: Path, pg_engine):
    # Two superseded (older) dated snapshots for title-12, plus the current one.
    old_dir = tmp_path / "ecfr" / "title-12" / "2026-09-01"
    old_dir.mkdir(parents=True)
    (old_dir / "part-1002.json").write_text(
        json.dumps(_make_ecfr_part("1002", "1002.1", "This is the STALE superseded text."))
    )

    new_dir = tmp_path / "ecfr" / "title-12" / "2026-09-23"
    new_dir.mkdir(parents=True)
    (new_dir / "part-1002.json").write_text(
        json.dumps(_make_ecfr_part("1002", "1002.1", "This is the CURRENT text."))
    )
    (tmp_path / "sec").mkdir(parents=True)

    stats = ingest_directory(tmp_path, pg_engine, FakeEmbeddings())

    assert stats.errors == []
    assert stats.inserted == 1  # only the latest snapshot's one section, not both

    with pg_engine.connect() as conn:
        rows = conn.execute(text("SELECT content FROM documents")).scalars().all()
    assert len(rows) == 1
    assert "CURRENT" in rows[0]
    assert "STALE" not in rows[0]


class _CountingEmbeddings(FakeEmbeddings):
    """FakeEmbeddings that counts how many texts it was asked to embed."""

    def __init__(self):
        super().__init__()
        self.texts_embedded = 0

    def embed_documents(self, texts):
        self.texts_embedded += len(texts)
        return super().embed_documents(texts)


def test_ingest_directory_resumes_by_skipping_chunks_already_stored(tmp_path: Path, pg_engine):
    # Free-tier embedding quotas mean a full ingest can stop partway (a
    # daily cap, a dropped connection). Re-running must pick up where it
    # left off instead of paying to re-embed everything already saved.
    snapshot = tmp_path / "ecfr" / "title-12" / "2026-09-23"
    snapshot.mkdir(parents=True)
    (snapshot / "part-1002.json").write_text(json.dumps(_make_ecfr_part("1002", "1002.1", "Section one text.")))
    (snapshot / "part-1003.json").write_text(json.dumps(_make_ecfr_part("1003", "1003.1", "Section two text.")))
    (tmp_path / "sec").mkdir(parents=True)

    first = _CountingEmbeddings()
    first_stats = ingest_directory(tmp_path, pg_engine, first)
    assert first_stats.inserted == 2
    assert first.texts_embedded == 2

    second = _CountingEmbeddings()
    second_stats = ingest_directory(tmp_path, pg_engine, second)

    assert second.texts_embedded == 0  # nothing re-embedded
    assert second_stats.skipped == 2
    assert second_stats.inserted == 0
    with pg_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM documents")).scalar_one() == 2
