from datetime import date

from fastapi.testclient import TestClient
from sqlalchemy import text

from src.api.main import AppDependencies, create_app
from src.config import Settings
from tests.conftest import requires_postgres
from tests.unit.test_admin_api import AUTH, PROFILE, TOKEN

WAGES = "name,uan,esic_ip,paid_days,daily_wage\nRavi Kumar,100000000001,1000000001,26,800\n"


def _client(engine) -> TestClient:
    deps = AppDependencies(engine=engine, embeddings=None, llm=None, reranker=None, settings=Settings(admin_token=TOKEN))
    return TestClient(create_app(deps))


def test_pack_requires_token():
    with _client(None) as c:
        assert c.post("/admin/businesses/1/compliance-pack", json={"month": "2026-10", "wages_csv": WAGES}).status_code == 401


@requires_postgres
def test_pack_builds_and_stores_nothing(pg_engine):
    with _client(pg_engine) as c:
        bid = c.post("/admin/businesses", json=PROFILE, headers=AUTH).json()["id"]
        r = c.post(f"/admin/businesses/{bid}/compliance-pack", headers=AUTH,
                   json={"month": "2026-10", "wages_csv": WAGES, "muster_csv": "name,uan\nRavi Kumar,100000000001\n"})
    assert r.status_code == 200
    body = r.json()
    assert body["month_label"] == "October 2026" and body["totals"]["workers"] == 1
    assert body["rows"][0]["epf_employee"] == 2496 and body["rows"][0]["name"] == "Ravi Kumar"
    assert body["ecr_text"].startswith("100000000001#~#Ravi Kumar#~#20800")
    assert body["register_csv"].startswith("Name,UAN")
    assert body["pf_esi_due"] == "2026-11-15" and body["muster_issues"] == []
    assert body["epf_ceiling"] == "25000"
    with pg_engine.connect() as conn:  # worker data is never written anywhere
        tables = [r[0] for r in conn.execute(text("SELECT tablename FROM pg_tables WHERE schemaname='public'"))]
        for t in tables:
            dump = conn.execute(text(f'SELECT CAST(t AS TEXT) FROM "{t}" t')).all()  # noqa: S608
            assert not any("100000000001" in str(row[0]) for row in dump), t


@requires_postgres
def test_pack_errors(pg_engine):
    with _client(pg_engine) as c:
        bid = c.post("/admin/businesses", json=PROFILE, headers=AUTH).json()["id"]
        url = f"/admin/businesses/{bid}/compliance-pack"
        assert c.post("/admin/businesses/999/compliance-pack", headers=AUTH, json={"month": "2026-10", "wages_csv": WAGES}).status_code == 404
        split = c.post(url, headers=AUTH, json={"month": "2026-09", "wages_csv": WAGES})
        assert split.status_code == 422 and "split" in split.json()["detail"]
        bad = c.post(url, headers=AUTH, json={"month": "2026-10", "wages_csv": "name,paid_days,daily_wage\nX,abc,800\n"})
        assert bad.status_code == 422 and bad.json()["detail"]["errors"][0]["line"] == 2
        assert c.post(url, headers=AUTH, json={"month": "2026-13", "wages_csv": WAGES}).status_code == 422
        for month in ("0000-01", "0001-01", "1900-01", "2016-12"):
            assert c.post(url, headers=AUTH, json={"month": month, "wages_csv": WAGES}).status_code == 422, month
        huge_cell = "name,paid_days,daily_wage,allowances\nX,26,800," + "9" * 200_000 + "\n"
        assert c.post(url, headers=AUTH, json={"month": "2026-10", "wages_csv": huge_cell}).status_code == 422
        assert c.post(url, headers=AUTH, json={"month": "2026-10", "wages_csv": "x" * 1_000_001}).status_code == 422
        future = date.today().replace(year=date.today().year + 2).strftime("%Y-%m")
        assert c.post(url, headers=AUTH, json={"month": future, "wages_csv": WAGES}).status_code == 422


def test_oversized_request_body_is_refused():
    with _client(None) as c:
        r = c.post("/admin/businesses/1/compliance-pack", headers={**AUTH, "content-length": "3000000"}, content=b"x")
    assert r.status_code == 413
