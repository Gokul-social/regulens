"""Schema for owner-facing tables: businesses, users, invoices and the alert ledger.

Raw SQL, same pattern as `indexer.ensure_schema`. Every owner-data table
carries a `business_id` (tenancy). Run `python -m src.db.app_schema` to set up
both the document index and these tables.
"""

from __future__ import annotations

from sqlalchemy import Engine, create_engine, text

from src.config import get_settings
from src.indexing.indexer import ensure_schema


def ensure_app_schema(engine: Engine) -> None:
    ddl = [
        """
        CREATE TABLE IF NOT EXISTS businesses (
            id SERIAL PRIMARY KEY,
            profile JSONB NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS users (
            id SERIAL PRIMARY KEY,
            business_id INT NOT NULL REFERENCES businesses(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('owner', 'admin', 'ca')),
            telegram_chat_id BIGINT UNIQUE,
            link_code TEXT UNIQUE,
            link_code_expires_at TIMESTAMPTZ
        );
        """,
        "CREATE INDEX IF NOT EXISTS users_business_id_idx ON users (business_id);",
        """
        CREATE TABLE IF NOT EXISTS alerts_sent (
            business_id INT NOT NULL REFERENCES businesses(id) ON DELETE CASCADE,
            obligation_id TEXT NOT NULL,
            due_date DATE NOT NULL,
            bucket INT NOT NULL,
            sent_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (business_id, obligation_id, due_date, bucket)
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS ask_log (
            id SERIAL PRIMARY KEY,
            business_id INT NOT NULL REFERENCES businesses(id) ON DELETE CASCADE,
            user_id INT NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            ist_date DATE NOT NULL,
            redaction_count INT NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """,
        "CREATE INDEX IF NOT EXISTS ask_log_user_date_idx ON ask_log (user_id, ist_date);",
        """
        CREATE TABLE IF NOT EXISTS invoices (
            id SERIAL PRIMARY KEY,
            business_id INT NOT NULL REFERENCES businesses(id) ON DELETE CASCADE,
            invoice_no TEXT NOT NULL,
            client TEXT NOT NULL,
            invoice_date DATE NOT NULL,
            acceptance_date DATE NOT NULL,
            agreed_days INT CHECK (agreed_days BETWEEN 0 AND 365),
            amount NUMERIC(14, 2) NOT NULL CHECK (amount > 0),
            paid_on DATE,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (business_id, invoice_no)
        );
        """,
        "CREATE INDEX IF NOT EXISTS invoices_business_id_idx ON invoices (business_id);",
    ]
    with engine.begin() as conn:
        for stmt in ddl:
            conn.execute(text(stmt))


def main() -> None:
    settings = get_settings()
    engine = create_engine(settings.database_url)
    ensure_schema(engine, embedding_dim=settings.embedding_dim)
    ensure_app_schema(engine)
    engine.dispose()


if __name__ == "__main__":
    main()
