"""Persistence for invoices. All values are bound parameters; every query is
scoped by business_id or by invoice id."""

from __future__ import annotations

from datetime import date

from sqlalchemy import Engine, text
from sqlalchemy.exc import IntegrityError

from src.receivables.service import InvoiceIn, InvoiceRecord

_COLS = "id, business_id, invoice_no, client, invoice_date, acceptance_date, agreed_days, amount, paid_on"
_INSERT = text(
    "INSERT INTO invoices (business_id, invoice_no, client, invoice_date, acceptance_date, "
    "agreed_days, amount, paid_on) VALUES (:b, :no, :client, :inv, :acc, :days, :amount, :paid) "
    "RETURNING id"
)


class DuplicateInvoice(Exception):
    def __init__(self, invoice_no: str | None = None) -> None:
        super().__init__(invoice_no or "")
        self.invoice_no = invoice_no


def _row(r) -> InvoiceRecord:
    return InvoiceRecord(
        id=r.id,
        business_id=r.business_id,
        invoice_no=r.invoice_no,
        client=r.client,
        invoice_date=r.invoice_date,
        acceptance_date=r.acceptance_date,
        agreed_days=r.agreed_days,
        amount=r.amount,
        paid_on=r.paid_on,
    )


def _params(business_id: int, inv: InvoiceIn) -> dict:
    return {
        "b": business_id,
        "no": inv.invoice_no,
        "client": inv.client,
        "inv": inv.invoice_date,
        "acc": inv.acceptance_date,
        "days": inv.agreed_days,
        "amount": inv.amount,
        "paid": inv.paid_on,
    }


def create_invoice(engine: Engine, business_id: int, inv: InvoiceIn) -> int:
    try:
        with engine.begin() as conn:
            return conn.execute(_INSERT, _params(business_id, inv)).scalar_one()
    except IntegrityError as exc:
        raise DuplicateInvoice(inv.invoice_no) from exc


def create_invoices(engine: Engine, business_id: int, invoices: list[InvoiceIn]) -> int:
    """Insert all in one transaction: either every row is saved or none is."""
    if not invoices:
        return 0
    numbers = [i.invoice_no for i in invoices]
    with engine.begin() as conn:
        clash = conn.execute(
            text("SELECT invoice_no FROM invoices WHERE business_id = :b AND invoice_no = ANY(:n) LIMIT 1"),
            {"b": business_id, "n": numbers},
        ).scalar()
        if clash is not None:
            raise DuplicateInvoice(clash)
        try:
            for inv in invoices:
                conn.execute(_INSERT, _params(business_id, inv))
        except IntegrityError as exc:  # lost a race with a concurrent insert
            raise DuplicateInvoice() from exc
    return len(invoices)


def list_invoices(engine: Engine, business_id: int) -> list[InvoiceRecord]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"SELECT {_COLS} FROM invoices WHERE business_id = :b ORDER BY acceptance_date, id"),
            {"b": business_id},
        ).all()
    return [_row(r) for r in rows]


def get_invoice(engine: Engine, invoice_id: int) -> InvoiceRecord | None:
    with engine.connect() as conn:
        row = conn.execute(text(f"SELECT {_COLS} FROM invoices WHERE id = :id"), {"id": invoice_id}).first()
    return _row(row) if row else None


def set_paid(engine: Engine, invoice_id: int, paid_on: date | None) -> bool:
    with engine.begin() as conn:
        result = conn.execute(
            text("UPDATE invoices SET paid_on = :p WHERE id = :id"), {"p": paid_on, "id": invoice_id}
        )
    return result.rowcount == 1


def delete_invoice(engine: Engine, invoice_id: int) -> bool:
    with engine.begin() as conn:
        result = conn.execute(text("DELETE FROM invoices WHERE id = :id"), {"id": invoice_id})
    return result.rowcount == 1
