from datetime import date, datetime, timezone
from decimal import Decimal

from src.bot.handlers import handle_update
from src.bot.messages import CA_FOOTER, HELP_TEXT, NOT_LINKED_TEXT
from src.business.demo import seed_demo_business
from src.business.repo import issue_link_code
from src.compliance.obligations import load_obligations
from src.receivables.repo import create_invoice
from src.receivables.service import InvoiceIn
from tests.conftest import requires_postgres
from tests.fakes import FakeChannel

TODAY = date(2026, 11, 26)
CHAT = 4321


def _send(engine, text, chat=CHAT):
    ch = FakeChannel()

    def ask(question):  # commands must never reach the LLM
        raise AssertionError("ask() called for a command")

    handle_update({"update_id": 1, "message": {"chat": {"id": chat}, "text": text}},
                  engine, ch, load_obligations(), TODAY, ask=ask)
    return [t for _, t in ch.sent]


def _setup(engine, invoices=True):
    bid = seed_demo_business(engine)
    _send(engine, f"/start {issue_link_code(engine, 1, datetime.now(timezone.utc))}")
    if invoices:
        for no, client, accepted, amount, paid in [
            ("INV-1", "Alpha Engineering Ltd", date(2026, 9, 1), "200000", None),
            ("INV-2", "Alpha Engineering Ltd", date(2026, 11, 20), "50000", None),  # not yet due
            ("INV-3", "Beta Tanks Pvt Ltd", date(2026, 10, 1), "120000", None),
            ("INV-4", "Gamma Power", date(2026, 9, 1), "80000", date(2026, 10, 16)),  # paid late
            ("INV-5", "Delta Works", date(2026, 9, 1), "30000", date(2026, 9, 10)),  # paid on time
        ]:
            create_invoice(engine, bid, InvoiceIn(invoice_no=no, client=client, invoice_date=accepted,
                                                  amount=Decimal(amount), paid_on=paid))
    return bid


def test_help_lists_new_commands():
    assert "/overdue" in HELP_TEXT and "/interest" in HELP_TEXT


@requires_postgres
def test_overdue_needs_a_linked_chat(pg_engine):
    seed_demo_business(pg_engine)
    assert _send(pg_engine, "/overdue", chat=999) == [NOT_LINKED_TEXT]


@requires_postgres
def test_overdue_lists_clients_most_overdue_first(pg_engine):
    _setup(pg_engine)
    [text] = _send(pg_engine, "/overdue")
    lines = text.splitlines()
    assert lines[0] == "Overdue bills as of 26 Nov 2026:"
    assert lines[1].startswith("• Alpha Engineering Ltd – ₹2,00,000 overdue, up to 71 days late")
    assert lines[2].startswith("• Beta Tanks Pvt Ltd – ₹1,20,000 overdue, up to 41 days late")
    assert "Gamma" not in text and "Delta" not in text  # paid bills are not overdue
    assert "Total overdue: ₹3,20,000" in text
    assert text.endswith(CA_FOOTER) and text.count(CA_FOOTER) == 1


@requires_postgres
def test_overdue_when_nothing_is_late(pg_engine):
    _setup(pg_engine, invoices=False)
    [text] = _send(pg_engine, "/overdue")
    assert text.startswith("No overdue bills") and text.endswith(CA_FOOTER)
    [none] = _send(pg_engine, "/interest")
    assert none.startswith("No bills recorded yet")


@requires_postgres
def test_interest_for_one_client_is_case_insensitive_partial_match(pg_engine):
    _setup(pg_engine)
    [text] = _send(pg_engine, "/interest alpha")
    assert "INV-1" in text and "INV-2" not in text  # INV-2 is not late, so no interest
    assert "Beta" not in text
    assert "3 × Bank Rate 5.75% = 17.25% a year, compounded monthly" in text
    assert text.endswith(CA_FOOTER)


@requires_postgres
def test_interest_includes_paid_late_bills_as_claimable(pg_engine):
    _setup(pg_engine)
    [text] = _send(pg_engine, "/interest gamma")
    assert "INV-4" in text and "paid 16 Oct 2026, 30 days late" in text


@requires_postgres
def test_interest_without_name_covers_all_and_unknown_client(pg_engine):
    _setup(pg_engine)
    [everyone] = _send(pg_engine, "/interest")
    assert all(n in everyone for n in ("INV-1", "INV-3", "INV-4")) and "INV-5" not in everyone
    [unknown] = _send(pg_engine, "/interest zeta")
    assert unknown.startswith("No bills found for “zeta”") and unknown.endswith(CA_FOOTER)
    [on_time] = _send(pg_engine, "/interest delta")
    assert on_time.startswith("No interest due from Delta Works")


def test_long_replies_are_split_under_telegram_limit():
    from src.bot.messages import split_message

    text = "\n".join(f"• line {i} " + "x" * 150 for i in range(60)) + "\n\n" + CA_FOOTER
    chunks = split_message(text)
    assert len(chunks) > 1 and all(len(c) <= 4000 for c in chunks)
    assert "".join(c + "\n" for c in chunks).count(CA_FOOTER) == 1 and chunks[-1].endswith(CA_FOOTER)
    assert split_message("short\n\n" + CA_FOOTER) == ["short\n\n" + CA_FOOTER]


@requires_postgres
def test_worst_case_interest_reply_is_sent_in_parts(pg_engine):
    bid = _setup(pg_engine, invoices=False)
    long_client = "C" * 120
    for i in range(40):
        create_invoice(pg_engine, bid, InvoiceIn(invoice_no=f"N{i:02d}" + "9" * 46, client=long_client,
                                                 invoice_date=date(2026, 8, 1), amount=Decimal("99999999.99")))
    sent = _send(pg_engine, "/interest c")
    assert len(sent) >= 2 and all(len(t) <= 4000 for t in sent)
    assert sent[-1].endswith(CA_FOOTER)
