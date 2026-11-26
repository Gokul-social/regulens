"""P4 invoice checker: GST rate for the time of supply (CGST s.14 on a rate
change, text in data/india/indiacode/cgst-2017), SAC check, arithmetic, and
price-escalation prompts. Rates come from research notes (gst.md)."""

from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.gstcheck.checker import GstCheckIn, check_invoice
from src.gstcheck.rates import load_service_rates, rate_on

TODAY = date(2026, 11, 26)
RATES = load_service_rates()


def chk(**kw):
    base = dict(service="job_work", supply_date="2026-10-01", invoice_date="2026-10-05",
                payment_date="2026-11-01", taxable_value="100000", rate_charged="18")
    base.update(kw)
    return check_invoice(GstCheckIn(**base), RATES, TODAY)


def test_rate_table_has_the_job_work_change():
    jw = RATES["job_work"]
    assert jw.sac == "9988"
    assert rate_on(jw, date(2025, 9, 21)) == Decimal("12")
    assert rate_on(jw, date(2025, 9, 22)) == Decimal("18")
    assert rate_on(jw, date(2019, 9, 30)) is None  # before the loaded history
    assert rate_on(RATES["manpower_supply"], date(2020, 1, 1)) == Decimal("18")
    assert RATES["works_contract_government"].confidence == "conflicting"


def test_shipped_rate_table_is_valid():
    for key, svc in RATES.items():
        assert svc.sac.isdigit() and svc.label and svc.guide
        assert svc.source_url.startswith("https://")
        for a, b in zip(svc.periods, svc.periods[1:]):
            assert a.to is not None and (b.start - a.to).days == 1  # contiguous, no overlap


def test_correct_invoice_after_change_is_ok():
    r = chk()
    assert r.status == "ok" and r.expected_rate == Decimal("18") and r.tax_difference == Decimal("0.00")


def test_billing_12_percent_after_change_is_under_charged():
    r = chk(rate_charged="12")
    assert r.status == "under_charged"
    assert r.tax_difference == Decimal("6000.00")


def test_over_charging_is_flagged():
    r = chk(service="job_work", supply_date="2025-08-01", invoice_date="2025-08-05", payment_date="2025-09-01")
    assert r.expected_rate == Decimal("12") and r.status == "over_charged"
    assert r.tax_difference == Decimal("-6000.00")


@pytest.mark.parametrize(
    "supply,invoice,payment,expected",
    [
        ("2025-09-10", "2025-09-25", "2025-10-10", "18"),  # s.14(a)(i): invoice and payment after
        ("2025-09-10", "2025-09-15", "2025-10-10", "12"),  # s.14(a)(ii): invoice before
        ("2025-09-10", "2025-09-25", "2025-09-20", "12"),  # s.14(a)(iii): payment before
        ("2025-09-25", "2025-09-15", "2025-10-10", "18"),  # s.14(b)(i): payment after
        ("2025-09-25", "2025-09-15", "2025-09-18", "12"),  # s.14(b)(ii): invoice and payment before
        ("2025-09-25", "2025-09-26", "2025-09-18", "18"),  # s.14(b)(iii): invoice after
    ],
)
def test_section_14_change_in_rate(supply, invoice, payment, expected):
    r = chk(supply_date=supply, invoice_date=invoice, payment_date=payment, rate_charged=expected)
    assert r.expected_rate == Decimal(expected) and r.status == "ok"
    assert "s.14" in r.basis


def test_unpaid_invoice_assumes_payment_after_today():
    r = chk(supply_date="2025-09-10", invoice_date="2025-09-15", payment_date=None, rate_charged="12")
    assert r.expected_rate == Decimal("12")  # supply + invoice before the change
    assert any("not received" in w for w in r.warnings)


def test_bank_credit_proviso_warns_only_when_it_could_flip_the_rate():
    # Paid (in the books) before the change, invoice after: a late bank credit would flip to 18%.
    r = chk(supply_date="2025-09-15", invoice_date="2025-09-25", payment_date="2025-09-20", rate_charged="12")
    assert r.expected_rate == Decimal("12")
    assert any("four working days" in w for w in r.warnings)
    # Payment after the change: the credit is after it too, so nothing can flip.
    r = chk(supply_date="2025-09-10", invoice_date="2025-09-25", payment_date="2025-09-23", rate_charged="18")
    assert not any("four working days" in w for w in r.warnings)
    # Everything before the change: no warning either.
    r = chk(supply_date="2025-09-01", invoice_date="2025-09-05", payment_date="2025-09-10", rate_charged="12")
    assert not any("four working days" in w for w in r.warnings)


def test_dates_before_loaded_history_are_unknown():
    r = chk(supply_date="2019-01-01", invoice_date="2019-01-05", payment_date="2019-02-01")
    assert r.status == "unknown" and r.expected_rate is None


def test_sac_mismatch_and_arithmetic_error():
    r = chk(sac="998519", gst_amount="17000")
    assert r.sac_ok is False and r.sac_expected == "9988"
    assert any("17,000" in w and "18,000" in w for w in r.warnings)
    assert chk(sac="998898").sac_ok is True and chk().sac_ok is None


def test_escalation_prompt_when_po_priced_before_change():
    r = chk(po_date="2025-06-01")
    msg = next(w for w in r.warnings if "PO" in w)
    assert "12%" in msg and "18%" in msg and "5.08%" in msg and "before GST" in msg


def test_conflicting_rate_is_surfaced():
    r = chk(service="works_contract_government", rate_charged="18")
    assert r.confidence == "conflicting"


def test_input_validation():
    for bad in ({"service": "nope"}, {"taxable_value": "0"}, {"rate_charged": "29"}, {"sac": "99A8"}):
        with pytest.raises((ValidationError, KeyError, ValueError)):
            chk(**bad)
