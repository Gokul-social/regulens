"""Token-protected P5 compliance pack API. Stateless: worker data is processed
in memory and returned; nothing is stored or logged."""

from __future__ import annotations

import re
from datetime import date
from decimal import Decimal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel

from src.api.admin import require_admin
from src.business.repo import get_business
from src.compliance.clock import today_ist
from src.payroll.pack import PackError, build_pack, default_labour_params, format_month, parse_muster_csv, parse_wage_csv

MAX_CSV_CHARS = 1_000_000

router = APIRouter(prefix="/admin", dependencies=[Depends(require_admin)])


class PackIn(BaseModel):
    month: str  # YYYY-MM
    wages_csv: str
    muster_csv: str | None = None


class PackRowOut(BaseModel):
    name: str
    uan: str | None
    esic_ip: str | None
    paid_days: int
    daily_wage: Decimal
    allowances: Decimal
    ot_hours: Decimal
    basic_da: Decimal
    ot_pay: Decimal
    gross: Decimal
    epf_wages: int
    epf_employee: int
    eps_employer: int
    epf_employer_diff: int
    esi_employee: Decimal
    esi_employer: Decimal
    net_pay: Decimal
    employer_cost: Decimal
    ncp_days: int
    below_min_wage: bool


class TotalsOut(BaseModel):
    workers: int
    gross: Decimal
    net_pay: Decimal
    epf_employee: int
    eps_employer: int
    epf_employer_diff: int
    esi_employee: Decimal
    esi_employer: Decimal
    employer_cost: Decimal


class PackOut(BaseModel):
    month_label: str
    rows: list[PackRowOut]
    totals: TotalsOut
    wages_due: date
    pf_esi_due: date
    warnings: list[str]
    muster_issues: list[str]
    ecr_text: str
    register_csv: str
    epf_ceiling: Decimal
    min_wage_daily: Decimal | None
    notes: dict[str, str]
    sources: dict[str, str]


@router.post("/businesses/{business_id}/compliance-pack")
def post_compliance_pack(business_id: int, body: PackIn, request: Request) -> PackOut:
    profile = get_business(request.app.state.deps.engine, business_id)
    if profile is None:
        raise HTTPException(status_code=404, detail="Business not found")
    m = re.fullmatch(r"(\d{4})-(\d{2})", body.month)
    if not m or not 1 <= int(m.group(2)) <= 12:
        raise HTTPException(status_code=422, detail="Month must look like 2026-10")
    year, month = int(m.group(1)), int(m.group(2))
    today = today_ist()
    if not 2017 <= year <= today.year:
        raise HTTPException(status_code=422, detail=f"Choose a month from 2017 to {today.year}")
    if date(year, month, 1) > today:
        raise HTTPException(status_code=422, detail="That month has not started yet")
    if len(body.wages_csv) > MAX_CSV_CHARS or len(body.muster_csv or "") > MAX_CSV_CHARS:
        raise HTTPException(status_code=422, detail="A file is larger than 1 MB")
    rows, errors = parse_wage_csv(body.wages_csv)
    if errors:
        raise HTTPException(
            status_code=422, detail={"errors": [{"line": e.line, "message": e.message} for e in errors[:50]]}
        )
    params = default_labour_params()
    try:
        muster = parse_muster_csv(body.muster_csv) if body.muster_csv else None
        pack = build_pack(rows, year, month, profile.state, params, muster)
    except PackError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return PackOut(
        month_label=format_month(year, month),
        rows=[
            PackRowOut(
                name=r.worker.name, uan=r.worker.uan, esic_ip=r.worker.esic_ip, paid_days=r.worker.paid_days,
                daily_wage=r.worker.daily_wage, allowances=r.worker.allowances, ot_hours=r.worker.ot_hours,
                basic_da=r.basic_da, ot_pay=r.ot_pay, gross=r.gross, epf_wages=r.epf_wages,
                epf_employee=r.epf_employee, eps_employer=r.eps_employer, epf_employer_diff=r.epf_employer_diff,
                esi_employee=r.esi_employee, esi_employer=r.esi_employer, net_pay=r.net_pay,
                employer_cost=r.employer_cost, ncp_days=r.ncp_days, below_min_wage=r.below_min_wage,
            )
            for r in pack.rows
        ],
        totals=TotalsOut(**pack.totals.__dict__),
        wages_due=pack.wages_due,
        pf_esi_due=pack.pf_esi_due,
        warnings=pack.warnings,
        muster_issues=pack.muster_issues,
        ecr_text=pack.ecr_text,
        register_csv=pack.register_csv,
        epf_ceiling=pack.epf_ceiling,
        min_wage_daily=pack.min_wage_daily,
        notes=params.notes,
        sources=params.sources,
    )
