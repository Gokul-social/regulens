from pathlib import Path

import pytest
from sqlalchemy import text

from src.common.models import Chunk
from src.indexing.indexer import compute_content_hash, embed_chunks, ensure_schema, ingest_directory, upsert_chunks, _existing_hashes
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


def test_ingest_directory_ingests_nothing_until_a_corpus_loader_exists(tmp_path: Path, pg_engine):
    stats = ingest_directory(tmp_path, pg_engine, FakeEmbeddings())

    assert (stats.inserted, stats.updated, stats.skipped, stats.errors) == (0, 0, 0, [])
    with pg_engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM documents")).scalar_one() == 0


def test_existing_hashes_reports_only_chunks_already_stored(pg_engine):
    # The resume logic in ingest_directory skips chunks whose content_hash is
    # already stored; exercise that lookup with directly-built chunks.
    stored = Chunk(text="Section one text.", metadata={"citation": "Section 1", "chunk_index": 0})
    fresh = Chunk(text="Section two text.", metadata={"citation": "Section 2", "chunk_index": 0})
    upsert_chunks(pg_engine, embed_chunks([stored], FakeEmbeddings()))

    stored_hash = compute_content_hash(stored.text, stored.metadata)
    fresh_hash = compute_content_hash(fresh.text, fresh.metadata)

    assert _existing_hashes(pg_engine, [stored_hash, fresh_hash]) == {stored_hash}
    assert _existing_hashes(pg_engine, []) == set()


def test_ingest_india_sample(pg_engine):
    data_dir = Path(__file__).resolve().parents[2] / "data"
    first = ingest_directory(data_dir, pg_engine, FakeEmbeddings())
    assert first.inserted > 0
    assert first.errors == []

    second = ingest_directory(data_dir, pg_engine, FakeEmbeddings())
    assert second.inserted == 0
    assert second.skipped == first.inserted


def test_reingest_refreshes_effective_to_without_reembedding(tmp_path: Path, pg_engine):
    import json

    doc = {
        "doc_id": "d1", "title": "T", "text": "Some placeholder rule text.",
        "source_url": "https://example.test", "issuer": "CBIC", "doc_type": "notification",
        "notification_no": "1/2025", "effective_from": "2025-01-01", "effective_to": None,
        "jurisdiction": "central", "status": "final", "confidence": "secondary_only",
    }
    path = tmp_path / "india" / "d1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(doc))
    first = ingest_directory(tmp_path, pg_engine, FakeEmbeddings())
    n = first.inserted
    assert n > 0

    class ExplodingEmbeddings(FakeEmbeddings):
        def embed_documents(self, texts):
            raise AssertionError("must not re-embed")

    path.write_text(json.dumps({**doc, "effective_to": "2025-09-21", "status": "repealed"}))
    second = ingest_directory(tmp_path, pg_engine, ExplodingEmbeddings())
    assert (second.inserted, second.updated, second.skipped, second.errors) == (0, n, 0, [])
    with pg_engine.connect() as conn:
        metas = conn.execute(text("SELECT metadata FROM documents")).scalars().all()
    assert len(metas) == n
    assert all(m["effective_to"] == "2025-09-21" and m["status"] == "repealed" for m in metas)
