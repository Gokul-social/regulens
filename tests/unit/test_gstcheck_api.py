from datetime import date

from fastapi.testclient import TestClient

import src.api.gstcheck as gst_api
from src.api.main import AppDependencies, create_app
from src.bot.messages import CA_FOOTER, HELP_TEXT, format_gst_rates
from src.config import Settings
from src.gstcheck.rates import default_service_rates

AUTH = {"Authorization": "Bearer t"}


def _client(monkeypatch) -> TestClient:
    monkeypatch.setattr(gst_api, "today_ist", lambda: date(2026, 11, 26))
    deps = AppDependencies(engine=None, embeddings=None, llm=None, reranker=None, settings=Settings(admin_token="t"))
    return TestClient(create_app(deps))


def test_gst_routes_require_token(monkeypatch):
    with _client(monkeypatch) as c:
        assert c.get("/admin/gst-rates").status_code == 401
        assert c.post("/admin/gst-check", json={}).status_code == 401


def test_rates_list(monkeypatch):
    with _client(monkeypatch) as c:
        rows = c.get("/admin/gst-rates", headers=AUTH).json()
    jw = next(r for r in rows if r["key"] == "job_work")
    assert jw["sac"] == "9988" and jw["current_rate"] == "18"
    assert jw["periods"][0] == {"start": "2019-10-01", "to": "2025-09-21", "rate": "12"}


def test_check_under_charged(monkeypatch):
    body = {"service": "job_work", "supply_date": "2026-10-01", "invoice_date": "2026-10-05",
            "payment_date": None, "taxable_value": "250000", "rate_charged": "12", "sac": "998898"}
    with _client(monkeypatch) as c:
        r = c.post("/admin/gst-check", json=body, headers=AUTH)
    assert r.status_code == 200
    out = r.json()
    assert out["status"] == "under_charged" and out["expected_rate"] == "18"
    assert out["tax_difference"] == "15000.00" and out["sac_ok"] is True


def test_check_validation(monkeypatch):
    with _client(monkeypatch) as c:
        bad = c.post("/admin/gst-check", headers=AUTH, json={"service": "nope", "supply_date": "2026-10-01",
                     "invoice_date": "2026-10-01", "taxable_value": "1", "rate_charged": "18"})
        assert bad.status_code == 422
        bad = c.post("/admin/gst-check", headers=AUTH, json={"service": "job_work", "supply_date": "2026-10-01",
                     "invoice_date": "2026-10-01", "taxable_value": "0", "rate_charged": "18"})
        assert bad.status_code == 422


def test_bot_gstrate_text():
    text = format_gst_rates(default_service_rates(), date(2026, 11, 26))
    assert "Job work for a GST-registered client" in text and "(SAC 9988): 18%" in text
    assert "was 12% until 21 Sep 2025" in text
    assert "sources disagree" in text  # government works contract is conflicting
    assert text.endswith(CA_FOOTER) and "/gstrate" in HELP_TEXT
