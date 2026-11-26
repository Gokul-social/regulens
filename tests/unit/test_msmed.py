"""MSMED Act 2006 s.15/s.16 maths, checked against the statute text in
data/india/indiacode/msmed-2006 (s0002 appointed day, s0015, s0016)."""

from datetime import date
from decimal import Decimal

import pytest

from src.receivables.msmed import (
    BankRate,
    add_months,
    bank_rate_on,
    load_bank_rates,
    msmed_interest,
    payment_due,
)

R = [
    BankRate(None, Decimal("5.50"), "secondary_only", "https://rbi.org.in/", ""),
    BankRate(date(2026, 10, 7), Decimal("5.75"), "secondary_only", "https://rbi.org.in/", ""),
]
LAKH = Decimal("100000")


def test_no_written_agreement_means_15_days():
    t = payment_due(date(2026, 1, 1), None)
    assert (t.due_date, t.term_days, t.capped) == (date(2026, 1, 16), 15, False)


def test_agreed_term_used_up_to_45_days():
    assert payment_due(date(2026, 1, 1), 30).due_date == date(2026, 1, 31)
    t = payment_due(date(2026, 1, 1), 45)
    assert (t.due_date, t.capped) == (date(2026, 2, 15), False)


def test_agreed_term_over_45_is_capped_by_law():
    t = payment_due(date(2026, 1, 1), 90)
    assert (t.due_date, t.term_days, t.capped) == (date(2026, 2, 15), 45, True)


def test_add_months_clamps_to_month_end():
    assert add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert add_months(date(2026, 1, 31), 2) == date(2026, 3, 31)
    assert add_months(date(2026, 11, 15), 3) == date(2027, 2, 15)


def test_bank_rate_lookup_and_unverified_start():
    assert bank_rate_on(R, date(2026, 10, 6)).rate_pct == Decimal("5.50")
    assert bank_rate_on(R, date(2026, 10, 7)).rate_pct == Decimal("5.75")
    assert bank_rate_on(R, date(2020, 1, 1)).effective_from is None


def test_no_interest_when_paid_on_or_before_due_date():
    r = msmed_interest(LAKH, date(2026, 11, 1), date(2026, 11, 1), R)
    assert (r.interest, r.days_late, r.start) == (Decimal("0.00"), 0, None)
    assert msmed_interest(LAKH, date(2026, 11, 1), date(2026, 10, 20), R).interest == Decimal("0.00")


def test_one_full_month_at_3x_bank_rate():
    # due 31 Oct, interest from 1 Nov; paid 30 Nov = one full month at 17.25%/12.
    r = msmed_interest(LAKH, date(2026, 10, 31), date(2026, 11, 30), R)
    assert r.interest == Decimal("1437.50")
    assert r.days_late == 30
    assert r.start == date(2026, 11, 1)
    assert r.rate_unverified is False


def test_part_month_is_pro_rated_by_days():
    # 15 of November's 30 days.
    assert msmed_interest(LAKH, date(2026, 10, 31), date(2026, 11, 15), R).interest == Decimal("718.75")


def test_monthly_rests_compound():
    r = msmed_interest(LAKH, date(2026, 10, 31), date(2027, 10, 31), R)
    expected = LAKH * ((1 + Decimal("0.014375")) ** 12 - 1)
    assert r.interest == expected.quantize(Decimal("0.01"))
    assert r.interest > LAKH * Decimal("0.1725")  # more than simple interest


def test_rate_change_applies_from_the_next_monthly_rest():
    # Month 1 starts 7 Sep (5.50% -> 1.375%/month), month 2 starts 7 Oct (5.75%).
    r = msmed_interest(LAKH, date(2026, 9, 6), date(2026, 11, 6), R)
    expected = LAKH * (Decimal("1.01375") * Decimal("1.014375") - 1)
    assert r.interest == expected.quantize(Decimal("0.01"))
    assert r.rate_unverified is True  # month 1 used the row with no verified start
    assert [b.rate_pct for b in r.rates_used] == [Decimal("5.50"), Decimal("5.75")]


def test_principal_must_be_positive():
    with pytest.raises(ValueError):
        msmed_interest(Decimal("0"), date(2026, 1, 1), date(2026, 3, 1), R)


def test_shipped_bank_rate_table_is_valid():
    rates = load_bank_rates()
    assert rates[0].effective_from is None
    assert all(r.effective_from for r in rates[1:])
    froms = [r.effective_from for r in rates[1:]]
    assert froms == sorted(froms) and len(set(froms)) == len(froms)
    assert all(Decimal("0") < r.rate_pct < Decimal("20") for r in rates)
    assert all(r.source_url.startswith("https://") for r in rates)
    assert all(r.confidence in {"verified_primary", "secondary_only", "conflicting"} for r in rates)


def test_bad_table_rejected(tmp_path):
    p = tmp_path / "r.json"
    p.write_text('[{"effective_from": "2026-01-01", "rate_pct": "5", "confidence": "secondary_only", "source_url": "https://x", "note": ""},'
                 ' {"effective_from": null, "rate_pct": "5", "confidence": "secondary_only", "source_url": "https://x", "note": ""}]')
    with pytest.raises(ValueError):
        load_bank_rates(p)
