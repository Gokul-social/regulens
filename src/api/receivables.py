"""Token-protected receivables API (P3 Track): invoices, MSMED interest, reminder drafts."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from src.api.admin import require_admin
from src.business.repo import get_business
from src.compliance.clock import today_ist
from src.receivables.msmed import bank_rate_on
from src.receivables.repo import (
    DuplicateInvoice,
    create_invoice,
    create_invoices,
    delete_invoice,
    get_invoice,
    list_invoices,
    set_paid,
)
from src.receivables.service import (
    InvoiceIn,
    InvoiceView,
    RowError,
    default_bank_rates,
    parse_csv,
    reminder_letter,
    summarise,
    view_invoice,
)

MAX_CSV_CHARS = 1_000_000

router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


class CsvImport(BaseModel):
    csv: str


class PaidUpdate(BaseModel):
    paid_on: date | None


class InvoiceOut(BaseModel):
    id: int
    invoice_no: str
    client: str
    invoice_date: date
    acceptance_date: date
    agreed_days: int | None
    amount: Decimal
    paid_on: date | None
    due_date: date
    term_days: int
    term_capped: bool
    status: str
    days_late: int
    interest: Decimal
    rate_unverified: bool


class ClientOut(BaseModel):
    client: str
    open_invoices: int
    outstanding: Decimal
    overdue: Decimal
    max_days_late: int
    interest: Decimal


class TotalsOut(BaseModel):
    outstanding: Decimal
    overdue: Decimal
    interest: Decimal


class BankRateOut(BaseModel):
    rate_pct: Decimal
    effective_from: date | None
    confidence: str
    source_url: str
    note: str


class ReceivablesOut(BaseModel):
    today: date
    invoices: list[InvoiceOut]
    clients: list[ClientOut]
    totals: TotalsOut
    bank_rate: BankRateOut


class Reminder(BaseModel):
    text: str = Field(description="Draft letter; the owner reviews it before sending")


def _engine(request: Request):
    return request.app.state.deps.engine


def _require_business(request: Request, business_id: int):
    profile = get_business(_engine(request), business_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Business not found")
    return profile


def _check_not_future(invoices: list[InvoiceIn], today: date) -> None:
    for inv in invoices:
        if inv.paid_on and inv.paid_on > today:
            raise HTTPException(status_code=422, detail=f"Invoice {inv.invoice_no}: paid date is in the future")


def _out(v: InvoiceView) -> InvoiceOut:
    r = v.record
    return InvoiceOut(
        id=r.id, invoice_no=r.invoice_no, client=r.client, invoice_date=r.invoice_date,
        acceptance_date=r.acceptance_date, agreed_days=r.agreed_days, amount=r.amount,
        paid_on=r.paid_on, due_date=v.due_date, term_days=v.term_days, term_capped=v.term_capped,
        status=v.status, days_late=v.days_late, interest=v.interest, rate_unverified=v.rate_unverified,
    )


@router.get("/businesses/{business_id}/invoices")
def read_receivables(business_id: int, request: Request) -> ReceivablesOut:
    _require_business(request, business_id)
    today = today_ist()
    rates = default_bank_rates()
    views = [view_invoice(r, today, rates) for r in list_invoices(_engine(request), business_id)]
    clients, totals = summarise(views)
    current = bank_rate_on(list(rates), today)
    return ReceivablesOut(
        today=today,
        invoices=[_out(v) for v in views],
        clients=[ClientOut(**c.__dict__) for c in clients],
        totals=TotalsOut(**totals.__dict__),
        bank_rate=BankRateOut(**current.__dict__),
    )


@router.post("/businesses/{business_id}/invoices")
def post_invoice(business_id: int, body: InvoiceIn, request: Request) -> dict:
    _require_business(request, business_id)
    _check_not_future([body], today_ist())
    try:
        return {"id": create_invoice(_engine(request), business_id, body)}
    except DuplicateInvoice as exc:
        raise HTTPException(status_code=409, detail=f"Invoice {exc.invoice_no} already exists") from exc


@router.post("/businesses/{business_id}/invoices/import")
def import_invoices(business_id: int, body: CsvImport, request: Request) -> dict:
    _require_business(request, business_id)
    if len(body.csv) > MAX_CSV_CHARS:
        raise HTTPException(status_code=422, detail={"errors": [{"line": 0, "message": "File is larger than 1 MB."}]})
    rows, errors = parse_csv(body.csv)
    today = today_ist()
    errors += [
        RowError(0, f"Invoice {inv.invoice_no}: paid date is in the future")
        for inv in rows
        if inv.paid_on and inv.paid_on > today
    ]
    if errors:
        raise HTTPException(
            status_code=422,
            detail={"errors": [{"line": e.line, "message": e.message} for e in errors[:50]]},
        )
    try:
        created = create_invoices(_engine(request), business_id, rows)
    except DuplicateInvoice as exc:
        detail = f"Invoice {exc.invoice_no} already exists" if exc.invoice_no else "Duplicate invoice number"
        raise HTTPException(status_code=409, detail=detail + "; nothing was imported.") from exc
    return {"created": created}


@router.put("/invoices/{invoice_id}/paid")
def put_paid(invoice_id: int, body: PaidUpdate, request: Request) -> dict:
    if body.paid_on and body.paid_on > today_ist():
        raise HTTPException(status_code=422, detail="Paid date is in the future")
    if not set_paid(_engine(request), invoice_id, body.paid_on):
        raise HTTPException(status_code=404, detail="Invoice not found")
    return {"id": invoice_id}


@router.delete("/invoices/{invoice_id}")
def remove_invoice(invoice_id: int, request: Request) -> dict:
    if not delete_invoice(_engine(request), invoice_id):
        raise HTTPException(status_code=404, detail="Invoice not found")
    return {"id": invoice_id}


@router.get("/invoices/{invoice_id}/reminder")
def get_reminder(invoice_id: int, request: Request) -> Reminder:
    engine = _engine(request)
    record = get_invoice(engine, invoice_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Invoice not found")
    if record.paid_on is not None:
        raise HTTPException(status_code=409, detail="This invoice is already paid")
    profile = get_business(engine, record.business_id)
    today = today_ist()
    view = view_invoice(record, today, default_bank_rates())
    return Reminder(text=reminder_letter(view, profile.name if profile else "", today))
