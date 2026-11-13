from datetime import datetime, timedelta, timezone

import pytest
from pydantic import ValidationError
from sqlalchemy import text

from src.business.models import BusinessProfile
from src.business.repo import (
    create_business,
    create_user,
    find_user_by_chat,
    get_business,
    issue_link_code,
    link_telegram,
    list_linked_users,
    update_business,
)
from tests.conftest import requires_postgres

NOW = datetime(2026, 11, 14, 9, 0, tzinfo=timezone.utc)


def _profile(**over) -> BusinessProfile:
    data = dict(
        name="Demo Fabricators",
        gstin="33AAAAA0000A1Z5",
        legal_form="partnership",
        state="TN",
        gst_registered=True,
        gst_scheme="monthly",
        turnover_inr=25_000_000,
        employee_count=12,
        tds_deductor=True,
        tax_audit_required=False,
    )
    data.update(over)
    return BusinessProfile(**data)


def test_gst_scheme_required_when_registered():
    with pytest.raises(ValidationError):
        _profile(gst_scheme=None)
    with pytest.raises(ValidationError):
        _profile(gst_registered=False, gst_scheme="monthly")
    assert _profile(gst_registered=False, gst_scheme=None, gstin=None).gst_scheme is None


@requires_postgres
def test_create_and_get_business_roundtrip(pg_engine):
    profile = _profile()
    bid = create_business(pg_engine, profile)
    assert get_business(pg_engine, bid) == profile
    assert get_business(pg_engine, bid + 999) is None
    updated = _profile(employee_count=30)
    assert update_business(pg_engine, bid, updated) is True
    assert get_business(pg_engine, bid) == updated
    assert update_business(pg_engine, bid + 999, updated) is False


@requires_postgres
def test_link_code_single_use(pg_engine):
    uid = create_user(pg_engine, create_business(pg_engine, _profile()), "Dad", "owner")
    code = issue_link_code(pg_engine, uid, NOW)
    assert len(code) == 8
    user = link_telegram(pg_engine, code, 111, NOW + timedelta(hours=1))
    assert user is not None and user.id == uid and user.telegram_chat_id == 111
    assert link_telegram(pg_engine, code, 222, NOW + timedelta(hours=1)) is None
    assert find_user_by_chat(pg_engine, 111).id == uid
    assert find_user_by_chat(pg_engine, 222) is None
    assert [u.id for u in list_linked_users(pg_engine)] == [uid]


@requires_postgres
def test_link_code_expired(pg_engine):
    uid = create_user(pg_engine, create_business(pg_engine, _profile()), "Dad", "owner")
    code = issue_link_code(pg_engine, uid, NOW)
    assert link_telegram(pg_engine, code, 111, NOW + timedelta(hours=25)) is None
    assert find_user_by_chat(pg_engine, 111) is None
    assert link_telegram(pg_engine, "nonexist", 111, NOW) is None


@requires_postgres
def test_chat_id_unique_across_users(pg_engine):
    bid = create_business(pg_engine, _profile())
    u1 = create_user(pg_engine, bid, "Dad", "owner")
    u2 = create_user(pg_engine, bid, "CA", "ca")
    assert link_telegram(pg_engine, issue_link_code(pg_engine, u1, NOW), 111, NOW).id == u1
    assert link_telegram(pg_engine, issue_link_code(pg_engine, u2, NOW), 111, NOW) is None
    assert find_user_by_chat(pg_engine, 111).id == u1
    assert [u.id for u in list_linked_users(pg_engine)] == [u1]


@requires_postgres
def test_delete_business_cascades_users(pg_engine):
    bid = create_business(pg_engine, _profile())
    create_user(pg_engine, bid, "Dad", "owner")
    with pg_engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO alerts_sent (business_id, obligation_id, due_date, bucket) "
                "VALUES (:b, 'gstr3b', '2026-12-20', 3)"
            ),
            {"b": bid},
        )
        conn.execute(text("DELETE FROM businesses WHERE id = :b"), {"b": bid})
        assert conn.execute(text("SELECT count(*) FROM users")).scalar_one() == 0
        assert conn.execute(text("SELECT count(*) FROM alerts_sent")).scalar_one() == 0
