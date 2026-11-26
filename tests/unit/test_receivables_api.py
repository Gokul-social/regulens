from datetime import date, timedelta

from fastapi.testclient import TestClient

import src.api.receivables as receivables_api
from src.api.main import AppDependencies, create_app
from src.compliance.obligations import load_obligations
from src.config import Settings
from tests.conftest import requires_postgres
from tests.unit.test_admin_api import AUTH, PROFILE, TOKEN

TODAY = date(2026, 11, 26)


def _client(engine, monkeypatch) -> TestClient:
    monkeypatch.setattr(receivables_api, "today_ist", lambda: TODAY)
    deps = AppDependencies(engine=engine, embeddings=None, llm=None, reranker=None,
                           settings=Settings(admin_token=TOKEN), obligations=load_obligations())
    return TestClient(create_app(deps))


def _business(c) -> int:
    return c.post("/admin/businesses", json=PROFILE, headers=AUTH).json()["id"]


INV = {"invoice_no": "INV-1", "client": "Alpha Engineering", "invoice_date": "2026-09-01", "amount": "100000"}


def test_receivables_routes_require_token(monkeypatch):
    with _client(None, monkeypatch) as c:
        assert c.get("/admin/businesses/1/invoices").status_code == 401
        assert c.post("/admin/businesses/1/invoices", json=INV).status_code == 401
        assert c.post("/admin/businesses/1/invoices/import", json={"csv": "x"}).status_code == 401
        assert c.put("/admin/invoices/1/paid", json={"paid_on": None}).status_code == 401
        assert c.delete("/admin/invoices/1").status_code == 401
        assert c.get("/admin/invoices/1/reminder").status_code == 401


@requires_postgres
def test_add_list_and_summary(pg_engine, monkeypatch):
    with _client(pg_engine, monkeypatch) as c:
        bid = _business(c)
        r = c.post(f"/admin/businesses/{bid}/invoices", json=INV, headers=AUTH)
        assert r.status_code == 200
        c.post(f"/admin/businesses/{bid}/invoices", json={**INV, "invoice_no": "INV-2", "invoice_date": "2026-11-20", "amount": "5000.50"}, headers=AUTH)
        body = c.get(f"/admin/businesses/{bid}/invoices", headers=AUTH).json()
    first = body["invoices"][0]
    assert first["invoice_no"] == "INV-1" and first["status"] == "overdue"
    assert first["due_date"] == "2026-09-16" and first["days_late"] == 71
    assert first["amount"] == "100000.00" and float(first["interest"]) > 0
    assert body["invoices"][1]["status"] == "due"
    assert body["clients"] == [{
        "client": "Alpha Engineering", "open_invoices": 2, "outstanding": "105000.50",
        "overdue": "100000.00", "max_days_late": 71, "interest": first["interest"],
    }]
    assert body["totals"]["overdue"] == "100000.00"
    assert body["bank_rate"]["rate_pct"] == "5.75" and body["bank_rate"]["effective_from"] == "2026-10-07"
    assert body["today"] == "2026-11-26"


@requires_postgres
def test_unknown_business_and_duplicate(pg_engine, monkeypatch):
    with _client(pg_engine, monkeypatch) as c:
        assert c.get("/admin/businesses/999/invoices", headers=AUTH).status_code == 404
        assert c.post("/admin/businesses/999/invoices", json=INV, headers=AUTH).status_code == 404
        bid = _business(c)
        assert c.post(f"/admin/businesses/{bid}/invoices", json=INV, headers=AUTH).status_code == 200
        dup = c.post(f"/admin/businesses/{bid}/invoices", json=INV, headers=AUTH)
        assert dup.status_code == 409 and "INV-1" in dup.json()["detail"]
        bad = c.post(f"/admin/businesses/{bid}/invoices", json={**INV, "amount": "0"}, headers=AUTH)
        assert bad.status_code == 422


@requires_postgres
def test_same_invoice_number_allowed_in_another_business(pg_engine, monkeypatch):
    with _client(pg_engine, monkeypatch) as c:
        a, b = _business(c), _business(c)
        assert c.post(f"/admin/businesses/{a}/invoices", json=INV, headers=AUTH).status_code == 200
        assert c.post(f"/admin/businesses/{b}/invoices", json=INV, headers=AUTH).status_code == 200
        assert len(c.get(f"/admin/businesses/{a}/invoices", headers=AUTH).json()["invoices"]) == 1


@requires_postgres
def test_csv_import_all_or_nothing(pg_engine, monkeypatch):
    good = "Bill No,Customer,Date,Amount\nA1,Alpha,01/09/2026,\"1,00,000\"\nA2,Beta,05/10/2026,2500\n"
    bad = "Bill No,Customer,Date,Amount\nB1,Alpha,01/09/2026,100\nB2,Beta,31/31/2026,2500\n"
    with _client(pg_engine, monkeypatch) as c:
        bid = _business(c)
        r = c.post(f"/admin/businesses/{bid}/invoices/import", json={"csv": bad}, headers=AUTH)
        assert r.status_code == 422
        assert r.json()["detail"]["errors"][0]["line"] == 3
        assert c.get(f"/admin/businesses/{bid}/invoices", headers=AUTH).json()["invoices"] == []
        r = c.post(f"/admin/businesses/{bid}/invoices/import", json={"csv": good}, headers=AUTH)
        assert r.status_code == 200 and r.json() == {"created": 2}
        again = c.post(f"/admin/businesses/{bid}/invoices/import", json={"csv": good}, headers=AUTH)
        assert again.status_code == 409
        assert len(c.get(f"/admin/businesses/{bid}/invoices", headers=AUTH).json()["invoices"]) == 2
        too_big = c.post(f"/admin/businesses/{bid}/invoices/import", json={"csv": "x" * 1_000_001}, headers=AUTH)
        assert too_big.status_code == 422


@requires_postgres
def test_mark_paid_unpaid_delete_and_reminder(pg_engine, monkeypatch):
    with _client(pg_engine, monkeypatch) as c:
        bid = _business(c)
        iid = c.post(f"/admin/businesses/{bid}/invoices", json=INV, headers=AUTH).json()["id"]
        letter = c.get(f"/admin/invoices/{iid}/reminder", headers=AUTH)
        assert letter.status_code == 200
        assert letter.json()["text"].startswith("DRAFT") and "Acme Works" in letter.json()["text"]
        assert c.put(f"/admin/invoices/{iid}/paid", json={"paid_on": "2026-10-16"}, headers=AUTH).status_code == 200
        inv = c.get(f"/admin/businesses/{bid}/invoices", headers=AUTH).json()["invoices"][0]
        # 17 Sep - 16 Oct: one month at 3 x 5.50% (the pre-7-Oct Bank Rate) = 1.375% of 1 lakh.
        assert inv["status"] == "paid_late" and inv["interest"] == "1375.00"
        assert c.get(f"/admin/invoices/{iid}/reminder", headers=AUTH).status_code == 409  # paid: no reminder
        future = (TODAY + timedelta(days=1)).isoformat()
        assert c.put(f"/admin/invoices/{iid}/paid", json={"paid_on": future}, headers=AUTH).status_code == 422
        assert c.put(f"/admin/invoices/{iid}/paid", json={"paid_on": None}, headers=AUTH).status_code == 200
        assert c.get(f"/admin/businesses/{bid}/invoices", headers=AUTH).json()["invoices"][0]["status"] == "overdue"
        assert c.delete(f"/admin/invoices/{iid}", headers=AUTH).status_code == 200
        assert c.delete(f"/admin/invoices/{iid}", headers=AUTH).status_code == 404
        assert c.put("/admin/invoices/999/paid", json={"paid_on": None}, headers=AUTH).status_code == 404
        assert c.get("/admin/invoices/999/reminder", headers=AUTH).status_code == 404
