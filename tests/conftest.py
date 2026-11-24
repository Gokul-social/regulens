"""Shared pytest fixtures. `pg_engine` talks to the real Postgres started by
`docker compose up -d` (see docker-compose.yml) rather than mocking the DB —
schema/index DDL and upsert/dedupe behavior are exactly the kind of thing a
mock would hide bugs in."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

TEST_DATABASE_URL = "postgresql+psycopg://regulens:regulens@localhost:5433/regulens"


def _postgres_available() -> bool:
    try:
        engine = create_engine(TEST_DATABASE_URL)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:
        return False


requires_postgres = pytest.mark.skipif(
    not _postgres_available(),
    reason="Postgres not reachable at localhost:5433; run `docker compose up -d` first.",
)


def _truncate_all(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE documents;"))
        conn.execute(text("TRUNCATE TABLE alerts_sent, ask_log, users, businesses RESTART IDENTITY CASCADE;"))


@pytest.fixture()
def pg_engine() -> Engine:
    from src.db.app_schema import ensure_app_schema
    from src.indexing.indexer import ensure_schema

    engine = create_engine(TEST_DATABASE_URL)
    ensure_schema(engine)
    ensure_app_schema(engine)
    _truncate_all(engine)
    yield engine
    _truncate_all(engine)
    engine.dispose()
