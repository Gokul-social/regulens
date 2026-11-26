import re
from datetime import datetime, timezone

from fastapi.testclient import TestClient
from sqlalchemy import text

from src.api.main import AppDependencies, create_app
from src.business.demo import seed_demo_business
from src.business.models import BusinessProfile
from src.business.repo import create_business, create_user, issue_link_code
from src.config import Settings
from tests.conftest import requires_postgres

TOKEN = "s3cret"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
PROFILE = dict(
    name="Acme Works",
    gstin="33AAAAA0000A1Z5",
    legal_form="proprietorship",
    state="TN",
    gst_registered=True,
    gst_scheme="monthly",
    turnover_inr=1000000,
    employee_count=5,
    tds_deductor=False,
    tax_audit_required=False,
)


def _client(engine, token: str | None = TOKEN) -> TestClient:
    deps = AppDependencies(
        engine=engine, embeddings=None, llm=None, reranker=None, settings=Settings(admin_token=token)
    )
    return TestClient(create_app(deps))


def test_admin_disabled_without_token():
    with _client(None, token=None) as c:
        r = c.post("/admin/businesses", json=PROFILE, headers=AUTH)
    assert r.status_code == 403


def test_admin_wrong_token():
    with _client(None) as c:
        assert c.post("/admin/businesses", json=PROFILE).status_code == 401
        r = c.post("/admin/businesses", json=PROFILE, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401


@requires_postgres
def test_create_business_missing_turnover_422(pg_engine):
    body = {k: v for k, v in PROFILE.items() if k != "turnover_inr"}
    with _client(pg_engine) as c:
        r = c.post("/admin/businesses", json=body, headers=AUTH)
    assert r.status_code == 422


@requires_postgres
def test_create_get_update_business(pg_engine):
    with _client(pg_engine) as c:
        bid = c.post("/admin/businesses", json=PROFILE, headers=AUTH).json()["id"]
        assert c.get(f"/admin/businesses/{bid}", headers=AUTH).json()["name"] == "Acme Works"
        r = c.put(f"/admin/businesses/{bid}", json={**PROFILE, "employee_count": 9}, headers=AUTH)
        assert r.status_code == 200
        assert c.get(f"/admin/businesses/{bid}", headers=AUTH).json()["employee_count"] == 9
        assert c.get("/admin/businesses/9999", headers=AUTH).status_code == 404
        assert c.put("/admin/businesses/9999", json=PROFILE, headers=AUTH).status_code == 404


@requires_postgres
def test_add_user_and_link_code_issued(pg_engine):
    with _client(pg_engine) as c:
        bid = c.post("/admin/businesses", json=PROFILE, headers=AUTH).json()["id"]
        r = c.post(f"/admin/businesses/{bid}/users", json={"name": "Dad", "role": "owner"}, headers=AUTH)
        assert r.status_code == 200
        uid = r.json()["id"]
        r = c.post(f"/admin/users/{uid}/link-code", headers=AUTH)
        assert r.status_code == 200
        body = r.json()
        assert re.fullmatch(r"[A-HJ-NP-Z2-9]{8}", body["code"])
        assert body["expires_at"]
        assert c.post("/admin/users/9999/link-code", headers=AUTH).status_code == 404
        r = c.post("/admin/businesses/9999/users", json={"name": "X", "role": "ca"}, headers=AUTH)
        assert r.status_code == 404
        r = c.post(f"/admin/businesses/{bid}/users", json={"name": "X", "role": "boss"}, headers=AUTH)
        assert r.status_code == 422


@requires_postgres
def test_link_code_alphabet(pg_engine):
    uid = create_user(pg_engine, create_business(pg_engine, BusinessProfile(**PROFILE)), "A", "owner")
    for _ in range(20):
        code = issue_link_code(pg_engine, uid, datetime.now(timezone.utc))
        assert re.fullmatch(r"[A-HJ-NP-Z2-9]{8}", code)


@requires_postgres
def test_seed_demo_idempotent(pg_engine):
    first = seed_demo_business(pg_engine)
    assert seed_demo_business(pg_engine) == first
    with pg_engine.connect() as conn:
        n = conn.execute(text("SELECT count(*) FROM businesses")).scalar_one()
        users = conn.execute(text("SELECT count(*) FROM users")).scalar_one()
    assert n == 1 and users == 1


@requires_postgres
def test_admin_calendar_endpoint(pg_engine, monkeypatch):
    from datetime import date

    from src.compliance.obligations import load_obligations

    monkeypatch.setattr("src.api.admin.today_ist", lambda: date(2026, 11, 14))
    deps = AppDependencies(
        engine=pg_engine,
        embeddings=None,
        llm=None,
        reranker=None,
        settings=Settings(admin_token=TOKEN),
        obligations=load_obligations(),
    )
    bid = seed_demo_business(pg_engine)
    with TestClient(create_app(deps)) as c:
        r = c.get(f"/admin/businesses/{bid}/calendar", headers=AUTH)
        assert r.status_code == 200
        rows = r.json()
        assert {"obligation_id", "name", "due_date", "period_label", "confidence", "note", "source_url"} <= set(rows[0])
        assert any(x["obligation_id"] == "gstr3b_monthly" and x["due_date"] == "2026-11-20" for x in rows)
        assert all(x["due_date"] <= "2026-12-14" for x in rows)
        r = c.get(f"/admin/businesses/{bid}/calendar?days=3", headers=AUTH)
        assert all(x["due_date"] <= "2026-11-17" for x in r.json())
        assert c.get(f"/admin/businesses/{bid}/calendar?days=0", headers=AUTH).status_code == 422
        assert c.get(f"/admin/businesses/{bid}/calendar?days=367", headers=AUTH).status_code == 422
        assert c.get("/admin/businesses/9999/calendar", headers=AUTH).status_code == 404
        assert c.get(f"/admin/businesses/{bid}/calendar").status_code == 401


@requires_postgres
def test_list_businesses_returns_id_and_name(pg_engine):
    with _client(pg_engine) as c:
        assert c.get("/admin/businesses", headers=AUTH).json() == []
        a = c.post("/admin/businesses", json=PROFILE, headers=AUTH).json()["id"]
        b = c.post("/admin/businesses", json={**PROFILE, "name": "Beta"}, headers=AUTH).json()["id"]
        r = c.get("/admin/businesses", headers=AUTH)
    assert r.status_code == 200
    assert r.json() == [{"id": a, "name": "Acme Works"}, {"id": b, "name": "Beta"}]


def test_list_businesses_requires_token():
    with _client(None) as c:
        assert c.get("/admin/businesses").status_code == 401


@requires_postgres
def test_list_users_shows_linked_flag_but_never_chat_id(pg_engine):
    with _client(pg_engine) as c:
        bid = c.post("/admin/businesses", json=PROFILE, headers=AUTH).json()["id"]
        owner = c.post(f"/admin/businesses/{bid}/users", json={"name": "Dad", "role": "owner"}, headers=AUTH).json()["id"]
        ca = c.post(f"/admin/businesses/{bid}/users", json={"name": "CA", "role": "ca"}, headers=AUTH).json()["id"]
        with pg_engine.begin() as conn:
            conn.execute(text("UPDATE users SET telegram_chat_id = 4242 WHERE id = :u"), {"u": owner})
        r = c.get(f"/admin/businesses/{bid}/users", headers=AUTH)
        assert c.get("/admin/businesses/9999/users", headers=AUTH).status_code == 404
    assert r.status_code == 200
    assert r.json() == [
        {"id": owner, "name": "Dad", "role": "owner", "linked": True},
        {"id": ca, "name": "CA", "role": "ca", "linked": False},
    ]
    assert "4242" not in r.text
