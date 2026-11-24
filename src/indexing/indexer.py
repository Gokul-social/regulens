"""PostgreSQL + pgvector schema management and batch ingestion.

`ensure_schema` is deliberately raw SQL, not a SQLAlchemy Table/Column
mapping: the generated tsvector column and the HNSW WITH (...) clause don't
have first-class SQLAlchemy constructs, and writing the DDL by hand keeps
it readable as exactly what will run.

`ingest_directory` is resumable: before embedding a batch it looks up which
chunks' `content_hash` values are already stored and skips them, so
re-running after an interrupted ingest (a free-tier daily quota, a dropped
connection) only embeds what's missing. Embedding calls are sent at most
EMBED_BATCH_SIZE texts at a time and wait-and-retry when the API reports a
rate limit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Any, Sequence

from langchain_core.embeddings import Embeddings
from sqlalchemy import Engine, bindparam, create_engine, text

from src.common.models import Chunk, EmbeddedChunk, IngestStats
from src.common.utils import batched, to_vector_literal
from src.config import get_settings
from src.indexing.chunker import chunk_legal_document
from src.legal.document import load_legal_documents

log = logging.getLogger("indexer")

# How many chunks go to embed_documents() per call. The client library splits
# a call into several HTTP requests whenever a batch passes 100 texts OR
# ~20,000 *estimated* tokens (it estimates 2x the word/punctuation count). If
# any later request in a split call is rate-limited, the whole call raises and
# the earlier requests' results -- already counted against quota -- are lost.
# Measured on the real corpus: chunks (capped at 3,000 chars) estimate at
# ~1,800 tokens median, 3,338 max, so 5 per call always fits one request
# (5 x 3,338 = 16,690). The free tier counts every text against its quota
# regardless of grouping, so small calls cost nothing extra.
EMBED_BATCH_SIZE = 5

# The free tier allows roughly 100 embedded texts per minute and answers with
# 429 RESOURCE_EXHAUSTED ("Please retry in 47.18s") past that. Waiting and
# retrying turns the limit into pacing instead of a crash.
_MAX_RATE_LIMIT_RETRIES = 30
_RETRY_AFTER_RE = re.compile(r"retry in ([\d.]+)s", re.IGNORECASE)
_DEFAULT_RETRY_WAIT_SECONDS = 60.0
_MAX_SINGLE_WAIT_SECONDS = 120.0
_RETRY_MARGIN_SECONDS = 2.0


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
    (which document, which notification, which effective date, which
    position in it)."""
    key_fields = {
        k: metadata.get(k)
        for k in (
            "source_url",
            "chunk_index",
            "citation",
            "doc_type",
            "doc_id",
            "notification_no",
            "effective_from",
        )
    }
    payload = json.dumps({"text": text_, "key": key_fields}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _is_rate_limit(exc: Exception) -> bool:
    return "RESOURCE_EXHAUSTED" in str(exc)


def _retry_wait_seconds(exc: Exception) -> float:
    match = _RETRY_AFTER_RE.search(str(exc))
    suggested = float(match.group(1)) if match else _DEFAULT_RETRY_WAIT_SECONDS
    return min(suggested, _MAX_SINGLE_WAIT_SECONDS) + _RETRY_MARGIN_SECONDS


def _embed_with_retry(embeddings: Embeddings, texts: list[str], max_retries: int) -> list[list[float]]:
    for attempt in range(max_retries + 1):
        try:
            return embeddings.embed_documents(texts)
        except Exception as exc:
            if not _is_rate_limit(exc):
                raise
            if "PerDay" in str(exc):
                # A daily cap (free tier: 1,000/day) won't clear by waiting
                # minutes, even though Google's error still suggests a
                # few-second retry. Stop now instead of retrying pointlessly.
                raise RuntimeError(
                    "Daily embedding quota reached (Gemini free tier: 1,000 per day). "
                    "Re-run tomorrow: chunks already saved will be skipped."
                ) from exc
            if attempt == max_retries:
                raise RuntimeError(
                    f"Embedding API still rate-limited after {max_retries} retries. "
                    "Re-run later: chunks already saved will be skipped."
                ) from exc
            wait = _retry_wait_seconds(exc)
            log.info(
                "Rate-limited by the embedding API; waiting %.0fs (retry %d/%d)",
                wait, attempt + 1, max_retries,
            )
            time.sleep(wait)
    raise AssertionError("unreachable")


def embed_chunks(
    chunks: Sequence[Chunk],
    embeddings: Embeddings,
    *,
    batch_size: int = EMBED_BATCH_SIZE,
    max_retries: int = _MAX_RATE_LIMIT_RETRIES,
) -> list[EmbeddedChunk]:
    embedded: list[EmbeddedChunk] = []
    for batch in batched(chunks, min(batch_size, EMBED_BATCH_SIZE)):
        vectors = _embed_with_retry(embeddings, [c.text for c in batch], max_retries)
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


_EXISTING_HASHES_SQL = text(
    "SELECT content_hash FROM documents WHERE content_hash IN :hashes"
).bindparams(bindparam("hashes", expanding=True))


def _existing_hashes(engine: Engine, hashes: Sequence[str]) -> set[str]:
    if not hashes:
        return set()
    with engine.connect() as conn:
        return set(conn.execute(_EXISTING_HASHES_SQL, {"hashes": list(hashes)}).scalars())


_REFRESH_METADATA_SQL = text(
    """
    UPDATE documents d SET metadata = v.m
    FROM jsonb_to_recordset(CAST(:payload AS jsonb)) AS v(h text, m jsonb)
    WHERE d.content_hash = v.h AND d.metadata IS DISTINCT FROM v.m
    """
)


def _refresh_metadata(engine: Engine, items: Sequence[tuple[str, dict[str, Any]]]) -> int:
    """Overwrite stored metadata for already-stored chunks and return how many
    rows actually changed. The content hash ignores fields such as
    `effective_to`, `status` and `confidence`, so without this a superseded
    rule would keep its stale metadata. No embedding is recomputed."""
    if not items:
        return 0
    payload = json.dumps([{"h": h, "m": m} for h, m in items], default=str)
    with engine.begin() as conn:
        return conn.execute(_REFRESH_METADATA_SQL, {"payload": payload}).rowcount


def ingest_directory(
    data_dir: Path, engine: Engine, embeddings: Embeddings, *, batch_size: int = 250
) -> IngestStats:
    docs = load_legal_documents(data_dir)
    chunks: list[Chunk] = [c for doc in docs for c in chunk_legal_document(doc)]
    documents = len(docs)

    log.info("Chunked %d documents into %d chunks", documents, len(chunks))
    total = IngestStats()
    processed = 0
    for batch in batched(chunks, batch_size):
        hashes = [compute_content_hash(c.text, c.metadata) for c in batch]
        stored = _existing_hashes(engine, hashes)
        todo = [c for c, h in zip(batch, hashes) if h not in stored]
        refreshed = _refresh_metadata(
            engine, [(h, c.metadata) for c, h in zip(batch, hashes) if h in stored]
        )
        total.updated += refreshed
        total.skipped += len(batch) - len(todo) - refreshed
        if todo:
            embedded = embed_chunks(todo, embeddings)
            batch_stats = upsert_chunks(engine, embedded, batch_size=batch_size)
            total.inserted += batch_stats.inserted
            total.updated += batch_stats.updated
            total.errors.extend(batch_stats.errors)
        processed += len(batch)
        log.info(
            "Progress %d/%d chunks: %d inserted, %d skipped (already stored), %d errors so far",
            processed, len(chunks), total.inserted, total.skipped, len(total.errors),
        )
    return total


def exit_code_for(stats: IngestStats) -> int:
    """Non-zero whenever *any* row failed, even if others in the same run
    succeeded -- a partial-batch failure is still a failure for anything
    (e.g. CI) that only checks the process exit code, not the log output."""
    return 1 if stats.errors else 0


def main() -> int:
    from src.common.embeddings import build_embeddings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    if not settings.google_api_key:
        raise SystemExit("GOOGLE_API_KEY is not set (see .env.example)")

    engine = create_engine(settings.database_url)
    ensure_schema(engine, settings.embedding_dim)
    embeddings = build_embeddings(settings)
    stats = ingest_directory(args.data_dir, engine, embeddings)
    log.info(
        "Done: %d inserted, %d updated, %d skipped (already stored), %d errors",
        stats.inserted, stats.updated, stats.skipped, len(stats.errors),
    )
    return exit_code_for(stats)


if __name__ == "__main__":
    raise SystemExit(main())
