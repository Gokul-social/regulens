import pytest
from sqlalchemy import text

from src.common.models import Chunk
from src.indexing.indexer import compute_content_hash, embed_chunks, ensure_schema, upsert_chunks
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
