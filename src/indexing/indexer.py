"""PostgreSQL + pgvector schema management and batch ingestion.

`ensure_schema` is deliberately raw SQL, not a SQLAlchemy Table/Column
mapping: the generated tsvector column and the HNSW WITH (...) clause don't
have first-class SQLAlchemy constructs, and writing the DDL by hand keeps
it readable as exactly what will run.

`upsert_chunks` dedupes on `content_hash` (see compute_content_hash) so
re-running ingestion over unchanged data is a no-op at the row level and a
changed chunk overwrites its old embedding in place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Sequence

from langchain_core.embeddings import Embeddings
from sqlalchemy import Engine, create_engine, text

from src.common.models import Chunk, EmbeddedChunk, IngestStats
from src.common.utils import batched, latest_ecfr_snapshot_dirs, to_vector_literal
from src.config import get_settings
from src.indexing.chunker import chunk_ecfr_part, chunk_sec_filing

log = logging.getLogger("indexer")


def ensure_schema(engine: Engine, embedding_dim: int = 768) -> None:
    ddl = [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        f"""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            embedding VECTOR({embedding_dim}),
            content_hash TEXT NOT NULL UNIQUE,
            tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """,
        "CREATE INDEX IF NOT EXISTS documents_embedding_hnsw_idx "
        "ON documents USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);",
        "CREATE INDEX IF NOT EXISTS documents_tsv_gin_idx ON documents USING gin (tsv);",
        "CREATE INDEX IF NOT EXISTS documents_metadata_gin_idx ON documents USING gin (metadata);",
    ]
    with engine.begin() as conn:
        for stmt in ddl:
            conn.execute(text(stmt))


def compute_content_hash(text_: str, metadata: dict[str, Any]) -> str:
    """A chunk's identity for dedup purposes: its text plus the metadata
    fields that make an otherwise-identical string a different chunk
    (which document, which item/citation, which position in it)."""
    key_fields = {
        k: metadata.get(k)
        for k in (
            "source_url",
            "chunk_index",
            "citation",
            "accession_number",
            "item",
            "part",
            "section_id",
            "doc_type",
        )
    }
    payload = json.dumps({"text": text_, "key": key_fields}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def embed_chunks(
    chunks: Sequence[Chunk], embeddings: Embeddings, *, batch_size: int = 250
) -> list[EmbeddedChunk]:
    embedded: list[EmbeddedChunk] = []
    for batch in batched(chunks, batch_size):
        vectors = embeddings.embed_documents([c.text for c in batch])
        for chunk, vector in zip(batch, vectors):
            embedded.append(
                EmbeddedChunk(
                    text=chunk.text,
                    metadata=chunk.metadata,
                    embedding=list(vector),
                    content_hash=compute_content_hash(chunk.text, chunk.metadata),
                )
            )
    return embedded


_UPSERT_SQL = text(
    """
    INSERT INTO documents (id, content, metadata, embedding, content_hash)
    VALUES (:id, :content, CAST(:metadata AS jsonb), CAST(:embedding AS vector), :content_hash)
    ON CONFLICT (content_hash) DO UPDATE SET
        content = EXCLUDED.content,
        metadata = EXCLUDED.metadata,
        embedding = EXCLUDED.embedding
    RETURNING (xmax = 0) AS inserted
    """
)


def upsert_chunks(
    engine: Engine, embedded: Sequence[EmbeddedChunk], *, batch_size: int = 250
) -> IngestStats:
    stats = IngestStats()
    for batch in batched(embedded, batch_size):
        try:
            with engine.begin() as conn:
                for ec in batch:
                    row = {
                        "id": str(uuid.uuid4()),
                        "content": ec.text,
                        "metadata": json.dumps(ec.metadata, default=str),
                        "embedding": to_vector_literal(ec.embedding),
                        "content_hash": ec.content_hash,
                    }
                    inserted = conn.execute(_UPSERT_SQL, row).scalar_one()
                    if inserted:
                        stats.inserted += 1
                    else:
                        stats.updated += 1
        except Exception as exc:  # a bad batch shouldn't abort the whole run
            stats.errors.append(str(exc))
    return stats


def ingest_directory(
    data_dir: Path, engine: Engine, embeddings: Embeddings, *, batch_size: int = 250
) -> IngestStats:
    chunks: list[Chunk] = []
    for filing_path in sorted((data_dir / "sec").glob("*/*.json")):
        filing = json.loads(filing_path.read_text())
        chunks.extend(chunk_sec_filing(filing))
    for snapshot_dir in latest_ecfr_snapshot_dirs(data_dir):
        for part_path in sorted(snapshot_dir.glob("part-*.json")):
            part = json.loads(part_path.read_text())
            chunks.extend(chunk_ecfr_part(part))

    log.info("Chunked %d documents into %d chunks", 0, len(chunks))
    total = IngestStats()
    for batch in batched(chunks, batch_size):
        embedded = embed_chunks(batch, embeddings, batch_size=batch_size)
        batch_stats = upsert_chunks(engine, embedded, batch_size=batch_size)
        total.inserted += batch_stats.inserted
        total.updated += batch_stats.updated
        total.errors.extend(batch_stats.errors)
        log.info(
            "Batch of %d: %d inserted, %d updated, %d errors",
            len(batch), batch_stats.inserted, batch_stats.updated, len(batch_stats.errors),
        )
    return total


def exit_code_for(stats: IngestStats) -> int:
    """Non-zero whenever *any* row failed, even if others in the same run
    succeeded -- a partial-batch failure is still a failure for anything
    (e.g. CI) that only checks the process exit code, not the log output."""
    return 1 if stats.errors else 0


def main() -> int:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    if not settings.google_api_key:
        raise SystemExit("GOOGLE_API_KEY is not set (see .env.example)")

    engine = create_engine(settings.database_url)
    ensure_schema(engine, settings.embedding_dim)
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, google_api_key=settings.google_api_key
    )
    stats = ingest_directory(args.data_dir, engine, embeddings)
    log.info("Done: %d inserted, %d updated, %d errors", stats.inserted, stats.updated, len(stats.errors))
    return exit_code_for(stats)


if __name__ == "__main__":
    raise SystemExit(main())
