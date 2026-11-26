"""P4 invoice checker: is the GST rate on this invoice right for its time of supply?

When the rate changed between the work, the invoice and the payment, CGST
s.14 decides the time of supply. Its six cases reduce to one rule: the rate
in force on at least two of the three dates applies (work done, invoice
issued, payment received). Pure functions: no DB, no LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from src.gstcheck.rates import ServiceRate, period_index, rate_on
from src.receivables.service import format_day, format_inr

Status = Literal["ok", "under_charged", "over_charged", "unknown"]
_PAISA = Decimal("0.01")


class GstCheckIn(BaseModel):
    service: str
    sac: str | None = Field(default=None, description="SAC on the invoice, 4 to 8 digits")
    supply_date: date  # work done / service provided
    invoice_date: date
    payment_date: date | None = None  # None: not received yet
    taxable_value: Decimal = Field(gt=0, max_digits=14, decimal_places=2)
    rate_charged: Decimal = Field(ge=0, le=28)
    gst_amount: Decimal | None = Field(default=None, ge=0, max_digits=14, decimal_places=2)
    po_date: date | None = None  # when the price was agreed

    @field_validator("sac")
    @classmethod
    def _sac_digits(cls, v: str | None) -> str | None:
        if v is None or not v.strip():
            return None
        v = v.strip()
        if not (v.isdigit() and 4 <= len(v) <= 8):
            raise ValueError("SAC must be 4 to 8 digits")
        return v


@dataclass(frozen=True)
class GstCheckResult:
    service: str
    expected_rate: Decimal | None
    status: Status
    tax_difference: Decimal  # expected tax minus charged tax; positive = short-charged
    basis: str
    sac_expected: str
    sac_ok: bool | None
    confidence: str
    source_url: str
    note: str
    warnings: list[str] = field(default_factory=list)


def _pct(d: Decimal) -> str:
    return f"{d.normalize():f}%"


def check_invoice(inv: GstCheckIn, rates: dict[str, ServiceRate], today: date) -> GstCheckResult:
    if inv.service not in rates:
        raise KeyError(f"unknown service type {inv.service!r}")
    svc = rates[inv.service]
    warnings: list[str] = []

    payment = inv.payment_date
    if payment is None:
        payment = max(today, inv.invoice_date)
    events = {"work done": inv.supply_date, "invoice": inv.invoice_date, "payment": payment}
    idx = {name: period_index(svc, d) for name, d in events.items()}

    expected: Decimal | None = None
    if any(i is None for i in idx.values()):
        missing = [f"{name} ({format_day(events[name])})" for name, i in idx.items() if i is None]
        basis = "No rate is loaded for " + ", ".join(missing) + ". Check with your CA."
    elif len(set(idx.values())) == 1:
        expected = svc.periods[idx["invoice"]].rate
        basis = f"All three dates fall in one rate period ({_pct(expected)})."
    else:
        counts: dict[int, int] = {}
        for i in idx.values():
            counts[i] = counts.get(i, 0) + 1
        winner = next((i for i, c in counts.items() if c >= 2), None)
        if winner is None:
            basis = "The dates span two rate changes. Check with your CA."
        else:
            expected = svc.periods[winner].rate
            change = svc.periods[max(idx.values())].start
            on_side = [n for n, i in idx.items() if i == winner]
            basis = (
                f"The rate changed on {format_day(change)}. Under CGST s.14 the rate in force on two of the "
                f"three dates applies: {' and '.join(on_side)} fall in the {_pct(expected)} period."
            )
            if inv.payment_date is None:
                warnings.append(
                    "Payment not received yet, so it is assumed to come after today. "
                    "If it was received earlier, enter the date and re-check."
                )
            elif inv.payment_date < change and (inv.supply_date >= change or inv.invoice_date >= change):
                warnings.append(
                    "The payment is dated before the rate change. Under the s.14 proviso, if the money reached "
                    "your bank more than four working days after the change, the bank-credit date counts as the "
                    "payment date, and that would change the rate. Check the credit date."
                )

    charged_tax = (inv.taxable_value * inv.rate_charged / 100).quantize(_PAISA, rounding=ROUND_HALF_UP)
    if expected is None:
        status: Status = "unknown"
        difference = Decimal("0.00")
    else:
        expected_tax = (inv.taxable_value * expected / 100).quantize(_PAISA, rounding=ROUND_HALF_UP)
        difference = expected_tax - charged_tax
        if inv.rate_charged == expected:
            status = "ok"
        elif inv.rate_charged < expected:
            status = "under_charged"
            warnings.append(
                f"GST is short by {format_inr(difference)}. Interest may apply on the shortfall. "
                "Usually a supplementary invoice or debit note fixes it; confirm with your CA."
            )
        else:
            status = "over_charged"
            warnings.append(
                f"GST is over-charged by {format_inr(-difference)}. A credit note to the client usually fixes it; "
                "confirm with your CA."
            )

    if inv.gst_amount is not None and abs(inv.gst_amount - charged_tax) > Decimal(1):
        warnings.append(
            f"The GST amount on the invoice ({format_inr(inv.gst_amount)}) does not match "
            f"{_pct(inv.rate_charged)} of the taxable value ({format_inr(charged_tax)})."
        )

    sac_ok = None if inv.sac is None else inv.sac.startswith(svc.sac)
    if sac_ok is False:
        warnings.append(f"SAC {inv.sac} does not belong to heading {svc.sac} for this service type.")

    if inv.po_date is not None and expected is not None:
        then = rate_on(svc, inv.po_date)
        if then is not None and then < expected:
            drop = ((expected - then) / (100 + expected) * 100).quantize(_PAISA, rounding=ROUND_HALF_UP)
            warnings.append(
                f"Your PO dated {format_day(inv.po_date)} was priced when GST was {_pct(then)}; it is now "
                f"{_pct(expected)}. If the price is GST-inclusive, what you keep before GST drops by about {drop}%. "
                "Check the PO's tax-change clause and ask for a revision."
            )

    return GstCheckResult(
        service=svc.key,
        expected_rate=expected,
        status=status,
        tax_difference=difference,
        basis=basis,
        sac_expected=svc.sac,
        sac_ok=sac_ok,
        confidence=svc.confidence,
        source_url=svc.source_url,
        note=svc.note,
        warnings=warnings,
    )
