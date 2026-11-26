from datetime import date
from pathlib import Path

from src.business.demo import seed_demo_business, seed_demo_invoices
from src.receivables.repo import list_invoices
from src.receivables.service import default_bank_rates, parse_csv, view_invoice
from tests.conftest import requires_postgres

TODAY = date(2026, 11, 26)
SAMPLE = Path(__file__).resolve().parents[2] / "data" / "india" / "sample" / "invoices_sample.csv"


@requires_postgres
def test_demo_invoices_cover_every_status_and_are_idempotent(pg_engine):
    bid = seed_demo_business(pg_engine)
    assert seed_demo_invoices(pg_engine, bid, TODAY) > 0
    assert seed_demo_invoices(pg_engine, bid, TODAY) == 0  # second run adds nothing
    views = [view_invoice(r, TODAY, default_bank_rates()) for r in list_invoices(pg_engine, bid)]
    assert {v.status for v in views} == {"overdue", "due", "paid", "paid_late"}
    assert any(v.term_capped for v in views)
    assert all(v.record.paid_on is None or v.record.paid_on <= TODAY for v in views)


def test_sample_csv_parses_cleanly():
    rows, errors = parse_csv(SAMPLE.read_text())
    assert errors == [] and len(rows) >= 5
    assert {r.invoice_no for r in rows}.isdisjoint({f"DF-{n}" for n in range(101, 120)})  # no clash with seed
