"""Token-protected P4 invoice checker API. Stateless: nothing is stored."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from src.api.admin import require_admin
from src.compliance.clock import today_ist
from src.gstcheck.checker import GstCheckIn, check_invoice
from src.gstcheck.rates import default_service_rates, rate_on

router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


class PeriodOut(BaseModel):
    start: date
    to: date | None
    rate: Decimal


class ServiceRateOut(BaseModel):
    key: str
    label: str
    sac: str
    guide: str
    current_rate: Decimal | None
    confidence: str
    note: str
    source_url: str
    periods: list[PeriodOut]


class GstCheckOut(BaseModel):
    service: str
    expected_rate: Decimal | None
    status: str
    tax_difference: Decimal
    basis: str
    sac_expected: str
    sac_ok: bool | None
    confidence: str
    source_url: str
    note: str
    warnings: list[str]


@router.get("/gst-rates")
def read_gst_rates() -> list[ServiceRateOut]:
    today = today_ist()
    return [
        ServiceRateOut(
            key=s.key, label=s.label, sac=s.sac, guide=s.guide, current_rate=rate_on(s, today),
            confidence=s.confidence, note=s.note, source_url=s.source_url,
            periods=[PeriodOut(start=p.start, to=p.to, rate=p.rate) for p in s.periods],
        )
        for s in default_service_rates().values()
    ]


@router.post("/gst-check")
def post_gst_check(body: GstCheckIn) -> GstCheckOut:
    rates = default_service_rates()
    if body.service not in rates:
        raise HTTPException(status_code=422, detail=f"Unknown service type {body.service!r}")
    result = check_invoice(body, rates, today_ist())
    return GstCheckOut(**result.__dict__)
