from datetime import date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from src.receivables.msmed import BankRate
from src.receivables.service import (
    InvoiceIn,
    InvoiceRecord,
    format_inr,
    parse_csv,
    reminder_letter,
    summarise,
    view_invoice,
)

RATES = [BankRate(None, Decimal("5.75"), "secondary_only", "https://rbi.org.in/", "")]
TODAY = date(2026, 11, 26)


def rec(id_=1, client="Alpha Engineering Ltd", amount="100000", accepted=date(2026, 9, 1), agreed=None, paid=None, no=None):
    return InvoiceRecord(
        id=id_, business_id=1, invoice_no=no or f"INV-{id_}", client=client,
        invoice_date=accepted, acceptance_date=accepted, agreed_days=agreed,
        amount=Decimal(amount), paid_on=paid,
    )


@pytest.mark.parametrize(
    "amount,expected",
    [("0", "₹0"), ("999.49", "₹999"), ("999.5", "₹1,000"), ("100000", "₹1,00,000"),
     ("4205000", "₹42,05,000"), ("123456789", "₹12,34,56,789")],
)
def test_format_inr_indian_grouping(amount, expected):
    assert format_inr(Decimal(amount)) == expected


def test_status_due_overdue_paid_and_paid_late():
    due = view_invoice(rec(accepted=date(2026, 11, 20)), TODAY, RATES)
    assert (due.status, due.due_date, due.interest) == ("due", date(2026, 12, 5), Decimal("0.00"))

    over = view_invoice(rec(accepted=date(2026, 10, 1), agreed=30), TODAY, RATES)
    assert over.status == "overdue" and over.due_date == date(2026, 10, 31)
    assert over.days_late == 26 and over.interest > 0

    on_time = view_invoice(rec(accepted=date(2026, 10, 1), paid=date(2026, 10, 10)), TODAY, RATES)
    assert (on_time.status, on_time.interest) == ("paid", Decimal("0.00"))

    late = view_invoice(rec(accepted=date(2026, 9, 1), paid=date(2026, 10, 16)), TODAY, RATES)
    assert late.status == "paid_late" and late.days_late == 30
    assert late.interest == Decimal("1437.50")  # one full month at 17.25%/12, stops at payment


def test_term_over_45_is_flagged():
    v = view_invoice(rec(accepted=date(2026, 9, 1), agreed=90), TODAY, RATES)
    assert v.term_capped and v.term_days == 45 and v.due_date == date(2026, 10, 16)


def test_summarise_by_client():
    views = [
        view_invoice(rec(1, "Alpha", "100000", date(2026, 9, 1)), TODAY, RATES),
        view_invoice(rec(2, "Alpha", "50000", date(2026, 11, 20)), TODAY, RATES),  # not yet due
        view_invoice(rec(3, "Beta", "300000", date(2026, 10, 1)), TODAY, RATES),
        view_invoice(rec(4, "Beta", "10000", date(2026, 9, 1), paid=date(2026, 10, 16)), TODAY, RATES),
    ]
    clients, totals = summarise(views)
    assert [c.client for c in clients] == ["Beta", "Alpha"]  # most overdue first
    alpha = clients[1]
    assert (alpha.open_invoices, alpha.outstanding, alpha.overdue) == (2, Decimal("150000"), Decimal("100000"))
    beta = clients[0]
    assert beta.outstanding == Decimal("300000") and beta.interest == views[2].interest + views[3].interest
    assert totals.outstanding == Decimal("450000")
    assert totals.overdue == Decimal("400000")
    assert totals.interest == sum(v.interest for v in views)


def test_invoice_in_validation():
    ok = InvoiceIn(invoice_no=" INV-1 ", client=" Alpha ", invoice_date="2026-09-01", amount="1500.50")
    assert (ok.invoice_no, ok.client, ok.acceptance_date) == ("INV-1", "Alpha", date(2026, 9, 1))
    for bad in ({"amount": "0"}, {"amount": "-5"}, {"invoice_no": "  "}, {"agreed_days": -1}, {"agreed_days": 400}, {"amount": "1.234"}):
        with pytest.raises(ValidationError):
            InvoiceIn(**{"invoice_no": "A", "client": "B", "invoice_date": "2026-09-01", "amount": "10", **bad})


def test_parse_csv_flexible_headers_dates_and_amounts():
    text = (
        "Bill No,Customer,Date,Amount,Accepted On,Credit Days,Paid On\n"
        "INV-1,Alpha,01/09/2026,\"₹1,50,000\",02-09-2026,30,\n"
        "\n"
        "INV-2,Beta,2026-10-05,Rs 2500.50,,,2026-11-01\n"
    )
    rows, errors = parse_csv(text)
    assert errors == []
    assert rows[0].invoice_no == "INV-1" and rows[0].amount == Decimal("150000")
    assert rows[0].invoice_date == date(2026, 9, 1) and rows[0].acceptance_date == date(2026, 9, 2)
    assert rows[0].agreed_days == 30 and rows[0].paid_on is None
    assert rows[1].amount == Decimal("2500.50") and rows[1].acceptance_date == date(2026, 10, 5)
    assert rows[1].agreed_days is None and rows[1].paid_on == date(2026, 11, 1)


def test_parse_csv_reports_line_numbers_and_duplicates():
    text = "invoice_no,client,invoice_date,amount\nA,X,2026-13-01,100\nB,X,2026-01-01,abc\nC,X,2026-01-01,5\nC,Y,2026-01-01,5\n"
    rows, errors = parse_csv(text)
    assert [e.line for e in errors] == [2, 3, 5]
    assert "date" in errors[0].message.lower()
    assert "duplicate" in errors[2].message.lower()


def test_parse_csv_missing_required_column():
    rows, errors = parse_csv("client,amount\nX,5\n")
    assert rows == [] and errors[0].line == 1 and "invoice_no" in errors[0].message


def test_parse_csv_row_limit():
    text = "invoice_no,client,invoice_date,amount\n" + "".join(f"I{i},X,2026-01-01,5\n" for i in range(2001))
    rows, errors = parse_csv(text)
    assert errors and "2000" in errors[0].message


def test_reminder_letter_is_a_draft_with_the_numbers():
    v = view_invoice(rec(accepted=date(2026, 9, 1), no="INV-77"), TODAY, RATES)
    text = reminder_letter(v, "Demo Fabricators", TODAY)
    assert text.startswith("DRAFT")
    for needle in ("INV-77", "Alpha Engineering Ltd", "₹1,00,000", format_inr(v.interest),
                   "section 15", "section 16", "Demo Fabricators", "[Udyam registration number]"):
        assert needle in text, needle


def test_parse_csv_rejects_two_columns_with_the_same_meaning():
    rows, errors = parse_csv("Bill No,Customer,Date,Total,GST,Amount\nA,X,2026-01-01,118000,18000,100000\n")
    assert rows == [] and errors[0].line == 1
    assert "Total" in errors[0].message and "Amount" in errors[0].message


def test_summarise_groups_client_names_ignoring_case_and_spaces():
    views = [
        view_invoice(rec(1, "Alpha Engineering Ltd", "100000", date(2026, 9, 1)), TODAY, RATES),
        view_invoice(rec(2, "alpha engineering ltd ", "50000", date(2026, 9, 1)), TODAY, RATES),
    ]
    clients, _ = summarise(views)
    assert len(clients) == 1
    assert clients[0].client == "Alpha Engineering Ltd" and clients[0].open_invoices == 2


def test_day_wording_is_singular_for_one():
    from src.receivables.service import days_text
    assert (days_text(1), days_text(2), days_text(0)) == ("1 day", "2 days", "0 days")
    one_day = view_invoice(rec(accepted=date(2026, 11, 10)), date(2026, 11, 26), RATES)  # due 25 Nov
    assert one_day.days_late == 1
    assert "is 1 day overdue" in reminder_letter(one_day, "Demo Fabricators", date(2026, 11, 26))


def test_invoice_csv_with_an_enormous_cell_is_an_error_not_a_crash():
    rows, errors = parse_csv("invoice_no,client,invoice_date,amount\nA," + "X" * 200_000 + ",2026-01-01,5\n")
    assert rows == [] and errors
