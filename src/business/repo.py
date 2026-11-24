"""Persistence for businesses and users. All values are bound parameters."""

from __future__ import annotations

import json
import secrets
import string
from datetime import datetime, timedelta

from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from src.business.models import BusinessProfile, UserRecord

LINK_CODE_TTL = timedelta(hours=24)
_LINK_ALPHABET = "".join(c for c in string.ascii_uppercase + string.digits if c not in "0O1I")
_USER_COLS = "id, business_id, name, role, telegram_chat_id"


def _user(row) -> UserRecord:
    return UserRecord(
        id=row.id,
        business_id=row.business_id,
        name=row.name,
        role=row.role,
        telegram_chat_id=row.telegram_chat_id,
    )


def create_business(engine: Engine, profile: BusinessProfile) -> int:
    with engine.begin() as conn:
        return conn.execute(
            text("INSERT INTO businesses (profile) VALUES (CAST(:p AS jsonb)) RETURNING id"),
            {"p": json.dumps(profile.model_dump(mode="json"))},
        ).scalar_one()


def get_business(engine: Engine, business_id: int) -> BusinessProfile | None:
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT profile FROM businesses WHERE id = :id"), {"id": business_id}
        ).first()
    return BusinessProfile.model_validate(row.profile) if row else None


def update_business(engine: Engine, business_id: int, profile: BusinessProfile) -> bool:
    with engine.begin() as conn:
        result = conn.execute(
            text("UPDATE businesses SET profile = CAST(:p AS jsonb) WHERE id = :id"),
            {"p": json.dumps(profile.model_dump(mode="json")), "id": business_id},
        )
    return result.rowcount == 1


def create_user(engine: Engine, business_id: int, name: str, role: str) -> int:
    with engine.begin() as conn:
        return conn.execute(
            text(
                "INSERT INTO users (business_id, name, role) "
                "VALUES (:b, :n, :r) RETURNING id"
            ),
            {"b": business_id, "n": name, "r": role},
        ).scalar_one()


def issue_link_code(engine: Engine, user_id: int, now: datetime) -> str:
    code = "".join(secrets.choice(_LINK_ALPHABET) for _ in range(8))
    with engine.begin() as conn:
        result = conn.execute(
            text(
                "UPDATE users SET link_code = :c, link_code_expires_at = :exp WHERE id = :id"
            ),
            {"c": code, "exp": now + LINK_CODE_TTL, "id": user_id},
        )
    if result.rowcount != 1:
        raise ValueError(f"unknown user id {user_id}")
    return code


def link_telegram(engine: Engine, code: str, chat_id: int, now: datetime) -> UserRecord | None:
    """Consume a link code and bind it to chat_id. None if the code is unknown,
    expired or already used, or if chat_id is already linked to another user."""
    stmt = text(
        f"""
        UPDATE users SET telegram_chat_id = :chat, link_code = NULL, link_code_expires_at = NULL
        WHERE link_code = :code AND link_code_expires_at > :now
          AND NOT EXISTS (
              SELECT 1 FROM users other
              WHERE other.telegram_chat_id = :chat AND other.id <> users.id
          )
        RETURNING {_USER_COLS}
        """
    )
    try:
        with engine.begin() as conn:
            row = conn.execute(stmt, {"chat": chat_id, "code": code, "now": now}).first()
    except IntegrityError:  # lost a race with a concurrent link of the same chat
        return None
    return _user(row) if row else None


def find_user_by_chat(engine: Engine, chat_id: int) -> UserRecord | None:
    with engine.connect() as conn:
        row = conn.execute(
            text(f"SELECT {_USER_COLS} FROM users WHERE telegram_chat_id = :c"), {"c": chat_id}
        ).first()
    return _user(row) if row else None


def list_linked_users(engine: Engine) -> list[UserRecord]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                f"SELECT {_USER_COLS} FROM users "
                "WHERE telegram_chat_id IS NOT NULL ORDER BY id"
            )
        ).all()
    return [_user(r) for r in rows]
