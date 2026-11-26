"""Receivables: invoice status, per-client totals, CSV import and reminder drafts.

Everything here is deterministic. Owner money data never goes to the LLM.
"""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from datetime import date, datetime
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

from src.receivables.msmed import BankRate, load_bank_rates, msmed_interest, payment_due

MAX_CSV_ROWS = 2000
Status = Literal["due", "overdue", "paid", "paid_late"]
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@lru_cache(maxsize=1)
def default_bank_rates() -> tuple[BankRate, ...]:
    return tuple(load_bank_rates())


class InvoiceIn(BaseModel):
    invoice_no: str = Field(min_length=1, max_length=50)
    client: str = Field(min_length=1, max_length=120)
    invoice_date: date
    acceptance_date: date | None = None  # day the work was accepted; defaults to invoice_date
    agreed_days: int | None = Field(default=None, ge=0, le=365)  # written credit term, if any
    amount: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    paid_on: date | None = None

    @field_validator("invoice_no", "client", mode="before")
    @classmethod
    def _strip(cls, v: object) -> object:
        return v.strip() if isinstance(v, str) else v

    @model_validator(mode="after")
    def _default_acceptance(self) -> "InvoiceIn":
        if self.acceptance_date is None:
            self.acceptance_date = self.invoice_date
        return self


@dataclass(frozen=True)
class InvoiceRecord:
    id: int
    business_id: int
    invoice_no: str
    client: str
    invoice_date: date
    acceptance_date: date
    agreed_days: int | None
    amount: Decimal
    paid_on: date | None


@dataclass(frozen=True)
class InvoiceView:
    record: InvoiceRecord
    due_date: date
    term_days: int
    term_capped: bool
    status: Status
    days_late: int
    interest: Decimal
    rate_unverified: bool


@dataclass(frozen=True)
class ClientSummary:
    client: str
    open_invoices: int
    outstanding: Decimal  # unpaid amount
    overdue: Decimal  # unpaid and past due
    max_days_late: int  # among unpaid invoices
    interest: Decimal  # on unpaid invoices to date, plus paid-late invoices (claimable)


@dataclass(frozen=True)
class Totals:
    outstanding: Decimal
    overdue: Decimal
    interest: Decimal


@dataclass(frozen=True)
class RowError:
    line: int
    message: str


def days_text(n: int) -> str:
    return f"{n} day" if n == 1 else f"{n} days"


def client_key(name: str) -> str:
    """Grouping key: case and spacing differences are the same client."""
    return " ".join(name.split()).casefold()


def view_invoice(rec: InvoiceRecord, today: date, rates) -> InvoiceView:
    terms = payment_due(rec.acceptance_date, rec.agreed_days)
    result = msmed_interest(rec.amount, terms.due_date, rec.paid_on or today, list(rates))
    if rec.paid_on is not None:
        status: Status = "paid_late" if result.days_late > 0 else "paid"
    else:
        status = "overdue" if today > terms.due_date else "due"
    return InvoiceView(
        record=rec,
        due_date=terms.due_date,
        term_days=terms.term_days,
        term_capped=terms.capped,
        status=status,
        days_late=result.days_late,
        interest=result.interest,
        rate_unverified=result.rate_unverified,
    )


def summarise(views: list[InvoiceView]) -> tuple[list[ClientSummary], Totals]:
    by_client: dict[str, list[InvoiceView]] = {}
    display: dict[str, str] = {}
    for v in views:
        key = client_key(v.record.client)
        display.setdefault(key, " ".join(v.record.client.split()))
        by_client.setdefault(key, []).append(v)
    clients = []
    for key, items in by_client.items():
        name = display[key]
        unpaid = [v for v in items if v.record.paid_on is None]
        clients.append(
            ClientSummary(
                client=name,
                open_invoices=len(unpaid),
                outstanding=sum((v.record.amount for v in unpaid), Decimal(0)),
                overdue=sum((v.record.amount for v in unpaid if v.status == "overdue"), Decimal(0)),
                max_days_late=max((v.days_late for v in unpaid), default=0),
                interest=sum((v.interest for v in items), Decimal(0)),
            )
        )
    clients.sort(key=lambda c: (-c.overdue, -c.outstanding, c.client.lower()))
    totals = Totals(
        outstanding=sum((c.outstanding for c in clients), Decimal(0)),
        overdue=sum((c.overdue for c in clients), Decimal(0)),
        interest=sum((c.interest for c in clients), Decimal(0)),
    )
    return clients, totals


def format_inr(amount: Decimal) -> str:
    """Whole rupees with Indian digit grouping: ₹12,34,567."""
    rupees = int(Decimal(amount).quantize(Decimal(1), rounding=ROUND_HALF_UP))
    sign, digits = ("-" if rupees < 0 else ""), str(abs(rupees))
    if len(digits) > 3:
        head, tail = digits[:-3], digits[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        digits = ",".join(groups) + "," + tail
    return f"{sign}₹{digits}"


def format_day(d: date) -> str:
    return f"{d.day:02d} {_MONTHS[d.month - 1]} {d.year}"


# ---------- CSV import ----------

_HEADER_ALIASES = {
    "invoice_no": {"invoice_no", "invoice", "invoice number", "invoice no", "bill no", "bill number", "bill"},
    "client": {"client", "customer", "buyer", "party", "client name", "customer name"},
    "invoice_date": {"invoice_date", "invoice date", "date", "bill date"},
    "amount": {"amount", "invoice amount", "bill amount", "total", "amount due"},
    "acceptance_date": {"acceptance_date", "acceptance date", "accepted on", "accepted", "work accepted"},
    "agreed_days": {"agreed_days", "agreed days", "credit days", "credit period", "terms", "payment terms"},
    "paid_on": {"paid_on", "paid on", "paid date", "payment date", "date paid"},
}
_REQUIRED = ("invoice_no", "client", "invoice_date", "amount")
_DATE_FORMATS = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%d.%m.%Y")


def _norm_header(h: str) -> str:
    return re.sub(r"\s+", " ", h.strip().lower().replace("_", " "))


def _canonical(header: str) -> str | None:
    h = _norm_header(header)
    for canon, aliases in _HEADER_ALIASES.items():
        if h in {_norm_header(a) for a in aliases}:
            return canon
    return None


def _parse_date(raw: str, field: str) -> date:
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(raw.strip(), fmt).date()
        except ValueError:
            continue
    raise ValueError(f"{field}: '{raw}' is not a date (use DD/MM/YYYY or YYYY-MM-DD)")


def _parse_amount(raw: str) -> Decimal:
    cleaned = re.sub(r"(?i)^\s*(₹|rs\.?|inr)\s*", "", raw).replace(",", "").replace(" ", "")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        raise ValueError(f"amount: '{raw}' is not a number") from None


def parse_csv(text: str) -> tuple[list[InvoiceIn], list[RowError]]:
    """All rows or none: the caller should save nothing when errors is non-empty."""
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
    try:
        header = next(reader, None)
    except csv.Error:
        return [], [RowError(1, "The header row is far too long, or this is not a valid CSV file.")]
    if not header:
        return [], [RowError(1, "The file is empty.")]
    columns = [_canonical(h) for h in header]
    for canon in {c for c in columns if c}:
        same = [h.strip() for h, c in zip(header, columns) if c == canon]
        if len(same) > 1:
            return [], [RowError(1, f"Columns {' and '.join(same)} both mean {canon}; keep only one.")]
    missing = [c for c in _REQUIRED if c not in columns]
    if missing:
        return [], [RowError(1, "Missing column(s): " + ", ".join(missing))]

    rows: list[InvoiceIn] = []
    errors: list[RowError] = []
    seen: set[str] = set()
    count = 0
    while True:
        try:
            cells = next(reader)
        except StopIteration:
            break
        except csv.Error:
            return [], [RowError(reader.line_num, "A cell is far too long, or this is not a valid CSV file.")]
        line = reader.line_num
        if not any(c.strip() for c in cells):
            continue
        count += 1
        if count > MAX_CSV_ROWS:
            return [], [RowError(line, f"Too many rows: the limit is {MAX_CSV_ROWS} per file.")]
        values = {col: cell.strip() for col, cell in zip(columns, cells) if col and cell.strip()}
        try:
            data: dict[str, object] = {
                "invoice_no": values.get("invoice_no", ""),
                "client": values.get("client", ""),
                "invoice_date": _parse_date(values.get("invoice_date", ""), "invoice date"),
                "amount": _parse_amount(values.get("amount", "")),
            }
            if "acceptance_date" in values:
                data["acceptance_date"] = _parse_date(values["acceptance_date"], "acceptance date")
            if "paid_on" in values:
                data["paid_on"] = _parse_date(values["paid_on"], "paid on")
            if "agreed_days" in values:
                if not values["agreed_days"].isdigit():
                    raise ValueError(f"agreed days: '{values['agreed_days']}' is not a whole number")
                data["agreed_days"] = int(values["agreed_days"])
            invoice = InvoiceIn(**data)
        except ValidationError as exc:
            first = exc.errors()[0]
            field = ".".join(str(p) for p in first["loc"]).replace("_", " ")
            errors.append(RowError(line, f"{field}: {first['msg']}"))
            continue
        except ValueError as exc:
            errors.append(RowError(line, str(exc)))
            continue
        if invoice.invoice_no in seen:
            errors.append(RowError(line, f"Duplicate invoice number {invoice.invoice_no} in this file."))
            continue
        seen.add(invoice.invoice_no)
        rows.append(invoice)
    return rows, errors


# ---------- reminder draft ----------


def reminder_letter(view: InvoiceView, business_name: str, today: date) -> str:
    r = view.record
    late = (
        f"It was due for payment on {format_day(view.due_date)} and is {days_text(view.days_late)} overdue today."
        if view.status == "overdue"
        else f"It is due for payment on {format_day(view.due_date)}."
    )
    interest = (
        f" On this invoice that comes to about {format_inr(view.interest)} up to today."
        if view.interest > 0
        else ""
    )
    return (
        "DRAFT – review before sending\n\n"
        f"Date: {format_day(today)}\n\n"
        f"To: {r.client}\n"
        f"Subject: Payment of invoice {r.invoice_no} dated {format_day(r.invoice_date)}\n\n"
        "Dear Sir/Madam,\n\n"
        f"Our invoice {r.invoice_no} dated {format_day(r.invoice_date)} for {format_inr(r.amount)} is unpaid. {late}\n\n"
        "We are a micro/small enterprise registered under the MSMED Act, 2006 "
        "(Udyam No. [Udyam registration number]). Under section 15 of the Act, payment must be made "
        "within the period agreed in writing, which cannot exceed 45 days from acceptance of the work. "
        "Under section 16, a delayed payment carries compound interest with monthly rests at three "
        f"times the bank rate notified by the Reserve Bank of India.{interest}\n\n"
        f"We value our relationship and request you to release {format_inr(r.amount)} at the earliest. "
        "Please let us know if anything is pending from our side.\n\n"
        "Thank you,\n"
        f"{business_name}\n"
    )
