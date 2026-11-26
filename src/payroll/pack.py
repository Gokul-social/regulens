"""P5 monthly compliance pack: wage sheet → EPF/ESI → ECR text → wage register,
plus a muster-roll name check. Pure functions; nothing is stored.

Worker personal data (names, UAN, ESIC numbers) is processed in memory and
returned to the admin only. It is never written to the database or sent to
the LLM (DPDP Act: collect and keep the minimum).

Wages follow the Code on Wages definition: basic + DA, with excluded
components (allowances, overtime) above 50% of total pay added back for PF.
Overtime is paid at twice the ordinary rate (daily wage / 8 per hour). All
parameters are dated data rows marked with their source confidence.
"""

from __future__ import annotations

import calendar
import csv
import difflib
import io
import json
import re
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError, field_validator

from src.receivables.service import RowError, format_day, format_inr

DEFAULT_PARAMS_PATH = Path(__file__).parent / "rules" / "labour_params_in.json"
MAX_ROWS = 2000
_PAISA = Decimal("0.01")
_RUPEE = Decimal("1")


class PackError(ValueError):
    """The pack cannot be built as asked (bad month, bad rows)."""


@dataclass(frozen=True)
class DatedAmount:
    start: date | None
    to: date | None
    amount: Decimal


@dataclass(frozen=True)
class LabourParams:
    epf_employee_pct: Decimal
    epf_employer_pct: Decimal
    eps_pct: Decimal
    epf_ceiling: tuple[DatedAmount, ...]
    epf_split_months: frozenset[str]
    esi_employee_pct: Decimal
    esi_employer_pct: Decimal
    esi_ceiling: Decimal
    min_wage_tn: tuple[DatedAmount, ...]
    min_wage_category: str
    overtime_multiplier: Decimal
    hours_per_day: Decimal
    wages_due_days: int
    pf_esi_due_day: int
    notes: dict[str, str] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)

    @staticmethod
    def _on(rows: tuple[DatedAmount, ...], day: date) -> Decimal | None:
        for r in rows:
            if (r.start is None or r.start <= day) and (r.to is None or day <= r.to):
                return r.amount
        return None

    def epf_ceiling_on(self, day: date) -> Decimal | None:
        return self._on(self.epf_ceiling, day)

    def min_wage_tn_on(self, day: date) -> Decimal | None:
        return self._on(self.min_wage_tn, day)


def _dated(rows: list[dict], key: str) -> tuple[DatedAmount, ...]:
    out = tuple(
        DatedAmount(
            date.fromisoformat(r["from"]) if r["from"] else None,
            date.fromisoformat(r["to"]) if r["to"] else None,
            Decimal(r[key]),
        )
        for r in rows
    )
    for a, b in zip(out, out[1:]):
        if a.to is None or b.start is None or b.start != a.to + timedelta(days=1):
            raise ValueError("dated rows must be contiguous and in order")
    if out[0].start is not None or out[-1].to is not None:
        raise ValueError("dated rows must cover all dates (first open start, last open end)")
    return out


def load_labour_params(path: Path = DEFAULT_PARAMS_PATH) -> LabourParams:
    raw = json.loads(Path(path).read_text())
    epf, esi, mw = raw["epf"], raw["esi"], raw["min_wage_tn"]
    for block in (epf, esi, mw):
        if block["confidence"] not in {"verified_primary", "secondary_only", "conflicting"}:
            raise ValueError("bad confidence")
        if not block["source_url"].startswith("https://"):
            raise ValueError("source_url must be https")
    return LabourParams(
        epf_employee_pct=Decimal(epf["employee_pct"]),
        epf_employer_pct=Decimal(epf["employer_pct"]),
        eps_pct=Decimal(epf["eps_pct"]),
        epf_ceiling=_dated(epf["ceiling"], "amount"),
        epf_split_months=frozenset(epf["split_months"]),
        esi_employee_pct=Decimal(esi["employee_pct"]),
        esi_employer_pct=Decimal(esi["employer_pct"]),
        esi_ceiling=Decimal(esi["ceiling"]),
        min_wage_tn=_dated(mw["rows"], "daily"),
        min_wage_category=mw["category"],
        overtime_multiplier=Decimal(raw["overtime_multiplier"]),
        hours_per_day=Decimal(raw["hours_per_day"]),
        wages_due_days=int(raw["wages_due_days_after_month"]),
        pf_esi_due_day=int(raw["pf_esi_due_day"]),
        notes={"epf": epf["note"], "esi": esi["note"], "min_wage": mw["note"]},
        sources={"epf": epf["source_url"], "esi": esi["source_url"], "min_wage": mw["source_url"]},
    )


@lru_cache(maxsize=1)
def default_labour_params() -> LabourParams:
    return load_labour_params()


class WorkerRow(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    uan: str | None = None
    esic_ip: str | None = None
    paid_days: int = Field(ge=0, le=31)  # days paid in the month, including paid weekly offs
    daily_wage: Decimal = Field(gt=0, max_digits=10, decimal_places=2)  # basic + DA per day
    allowances: Decimal = Field(default=Decimal(0), ge=0, max_digits=12, decimal_places=2)  # monthly
    ot_hours: Decimal = Field(default=Decimal(0), ge=0, le=300, max_digits=6, decimal_places=2)

    @field_validator("name", mode="before")
    @classmethod
    def _name(cls, v: object) -> object:
        if isinstance(v, str):
            if re.search(r"[\x00-\x08\x0a-\x1f\x7f]", v):
                raise ValueError("name contains control characters")
            return " ".join(v.split())
        return v

    @field_validator("uan")
    @classmethod
    def _uan(cls, v: str | None) -> str | None:
        v = (v or "").strip()
        if not v:
            return None
        if not re.fullmatch(r"\d{12}", v):
            raise ValueError("UAN must be 12 digits")
        return v

    @field_validator("esic_ip")
    @classmethod
    def _ip(cls, v: str | None) -> str | None:
        v = (v or "").strip()
        if not v:
            return None
        if not re.fullmatch(r"\d{10}", v):
            raise ValueError("ESIC IP number must be 10 digits")
        return v


@dataclass(frozen=True)
class PackRow:
    worker: WorkerRow
    basic_da: Decimal
    ot_pay: Decimal
    gross: Decimal
    pf_base: Decimal  # Code on Wages "wages" (50% rule applied), before the ceiling
    epf_wages: int
    eps_wages: int
    edli_wages: int
    epf_employee: int
    eps_employer: int
    epf_employer_diff: int
    esi_employee: Decimal
    esi_employer: Decimal
    net_pay: Decimal
    employer_cost: Decimal
    ncp_days: int
    below_min_wage: bool


@dataclass(frozen=True)
class PackTotals:
    workers: int
    gross: Decimal
    net_pay: Decimal
    epf_employee: int
    eps_employer: int
    epf_employer_diff: int
    esi_employee: Decimal
    esi_employer: Decimal
    employer_cost: Decimal


@dataclass(frozen=True)
class Pack:
    year: int
    month: int
    rows: list[PackRow]
    totals: PackTotals
    wages_due: date
    pf_esi_due: date
    warnings: list[str]
    muster_issues: list[str]
    ecr_text: str
    register_csv: str
    epf_ceiling: Decimal
    min_wage_daily: Decimal | None


def _r(x: Decimal) -> int:
    return int(x.quantize(_RUPEE, rounding=ROUND_HALF_UP))


def _p(x: Decimal) -> Decimal:
    return x.quantize(_PAISA, rounding=ROUND_HALF_UP)


def _norm(name: str) -> str:
    return " ".join(name.split()).casefold()


def build_pack(
    workers: list[WorkerRow],
    year: int,
    month: int,
    state: str,
    params: LabourParams,
    muster: list[tuple[str, str | None]] | None = None,
) -> Pack:
    label = f"{year:04d}-{month:02d}"
    if label in params.epf_split_months:
        raise PackError(
            f"{calendar.month_name[month]} {year} is a split month for the EPF ceiling (days 1–16 old, "
            "17 onwards new) and sources disagree on the EPS wage. Use the EPFO calculator for this month."
        )
    if not workers:
        raise PackError("The wage sheet has no workers.")
    days_in_month = calendar.monthrange(year, month)[1]
    first, last = date(year, month, 1), date(year, month, days_in_month)
    uans = [w.uan for w in workers if w.uan]
    dupes = sorted({u for u in uans if uans.count(u) > 1})
    if dupes:
        raise PackError("The same UAN appears more than once: " + ", ".join(dupes))
    ips = [w.esic_ip for w in workers if w.esic_ip]
    dupe_ips = sorted({i for i in ips if ips.count(i) > 1})
    if dupe_ips:
        raise PackError("The same ESIC IP number appears more than once: " + ", ".join(dupe_ips))
    for w in workers:
        if w.paid_days > days_in_month:
            raise PackError(f"{w.name}: {w.paid_days} paid days, but the month has {days_in_month}.")

    ceiling = params.epf_ceiling_on(first)
    old_ceiling = params.epf_ceiling_on(first - timedelta(days=365))
    min_wage = params.min_wage_tn_on(first) if state.upper() == "TN" else None
    hourly_factor = params.overtime_multiplier / params.hours_per_day

    rows: list[PackRow] = []
    warnings: list[str] = []
    for w in workers:
        basic_da = _p(w.daily_wage * w.paid_days)
        ot_pay = _p(w.daily_wage * hourly_factor * w.ot_hours)
        gross = basic_da + _p(w.allowances) + ot_pay
        excluded = _p(w.allowances) + ot_pay
        pf_base = basic_da + max(Decimal(0), excluded - _p(gross / 2))
        epf_w = _r(min(pf_base, ceiling))  # ECR carries whole-rupee wages; contributions follow them
        ee = _r(Decimal(epf_w) * params.epf_employee_pct / 100)
        er_total = _r(Decimal(epf_w) * params.epf_employer_pct / 100)
        eps = _r(Decimal(epf_w) * params.eps_pct / 100)
        if gross <= params.esi_ceiling:
            esi_ee = _p(gross * params.esi_employee_pct / 100)
            esi_er = _p(gross * params.esi_employer_pct / 100)
        else:
            esi_ee = esi_er = Decimal("0.00")
        below = min_wage is not None and w.daily_wage < min_wage
        if below:
            warnings.append(
                f"{w.name}: daily wage ₹{w.daily_wage} is below the TN minimum of "
                f"₹{min_wage} for {params.min_wage_category}."
            )
        if w.uan is None:
            warnings.append(f"{w.name}: no UAN, so this worker is left out of the ECR file. Register them on EPFO.")
        if w.esic_ip is None and gross <= params.esi_ceiling:
            warnings.append(f"{w.name}: no ESIC IP number, but ESI applies at this wage.")
        rows.append(
            PackRow(
                worker=w, basic_da=basic_da, ot_pay=ot_pay, gross=gross, pf_base=pf_base,
                epf_wages=epf_w, eps_wages=epf_w, edli_wages=epf_w,
                epf_employee=ee, eps_employer=eps, epf_employer_diff=er_total - eps,
                esi_employee=esi_ee, esi_employer=esi_er,
                net_pay=gross - ee - esi_ee,
                employer_cost=gross + er_total + esi_er,
                ncp_days=days_in_month - w.paid_days,
                below_min_wage=below,
            )
        )

    if state.upper() != "TN":
        warnings.append(f"The minimum wage for state {state.upper()} is not loaded, so it was not checked.")
    if old_ceiling is not None and ceiling > old_ceiling:
        extra = sum(
            (min(r.pf_base, ceiling) - min(r.pf_base, old_ceiling) for r in rows), Decimal(0)
        ) * params.epf_employer_pct / 100
        if extra > 0:
            affected = sum(1 for r in rows if r.pf_base > old_ceiling)
            warnings.append(
                f"PF now applies on wages up to {format_inr(ceiling)} (was {format_inr(old_ceiling)}). For "
                f"{affected} worker(s) your employer PF this month is {format_inr(extra)} higher than on the old "
                "ceiling, and the workers' own PF rises by the same amount. Revisit your billing rates and the "
                "escalation clauses in your POs."
            )
    if min_wage is not None:
        prior = params.min_wage_tn_on(first - timedelta(days=1))
        if prior is not None and prior != min_wage:
            warnings.append(
                f"The TN minimum wage changed this month (₹{prior} → ₹{min_wage} a day). Check your POs' "
                "escalation clauses."
            )
        if params.min_wage_tn[0].start is None and params.min_wage_tn_on(first) == params.min_wage_tn[0].amount:
            warnings.append(
                f"For this month the TN minimum wage used is ₹{min_wage} a day, the pre-revision rate; its start "
                "date is not verified."
            )

    issues: list[str] = []
    if muster is not None:
        by_uan = {u: n for n, u in muster if u}
        muster_names = {_norm(n): n for n, _ in muster}
        seen: set[str] = set()
        for w in workers:
            if w.uan and w.uan in by_uan:
                seen.add(_norm(by_uan[w.uan]))
                if _norm(by_uan[w.uan]) != _norm(w.name):
                    issues.append(
                        f"UAN {w.uan}: the wage sheet says “{w.name}”, the muster roll says “{by_uan[w.uan]}”."
                    )
            elif _norm(w.name) in muster_names:
                seen.add(_norm(w.name))
            else:
                close = difflib.get_close_matches(_norm(w.name), list(muster_names), n=1, cutoff=0.8)
                hint = f" Did you mean “{muster_names[close[0]]}”?" if close else ""
                issues.append(f"“{w.name}” is not on the muster roll.{hint}")
        for key, original in muster_names.items():
            if key not in seen:
                issues.append(f"“{original}” is on the muster roll but missing from the wage sheet.")

    totals = PackTotals(
        workers=len(rows),
        gross=sum((r.gross for r in rows), Decimal(0)),
        net_pay=sum((r.net_pay for r in rows), Decimal(0)),
        epf_employee=sum(r.epf_employee for r in rows),
        eps_employer=sum(r.eps_employer for r in rows),
        epf_employer_diff=sum(r.epf_employer_diff for r in rows),
        esi_employee=sum((r.esi_employee for r in rows), Decimal(0)),
        esi_employer=sum((r.esi_employer for r in rows), Decimal(0)),
        employer_cost=sum((r.employer_cost for r in rows), Decimal(0)),
    )
    next_month = last + timedelta(days=1)
    return Pack(
        year=year, month=month, rows=rows, totals=totals,
        wages_due=last + timedelta(days=params.wages_due_days),
        pf_esi_due=next_month.replace(day=params.pf_esi_due_day),
        warnings=warnings, muster_issues=issues,
        ecr_text=_ecr(rows), register_csv=_register(rows),
        epf_ceiling=ceiling, min_wage_daily=min_wage,
    )


def _ecr(rows: list[PackRow]) -> str:
    """EPFO ECR text layout: 11 fields separated by #~#, whole rupees."""
    lines = []
    for r in rows:
        if r.worker.uan is None:
            continue
        name = r.worker.name.replace("#", " ").replace("~", " ")
        fields = [r.worker.uan, name, _r(r.gross), r.epf_wages, r.eps_wages, r.edli_wages,
                  r.epf_employee, r.eps_employer, r.epf_employer_diff, r.ncp_days, 0]
        lines.append("#~#".join(str(f) for f in fields))
    return "".join(line + "\n" for line in lines)


def _cell(value: object) -> str:
    text = str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def _register(rows: list[PackRow]) -> str:
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow([
        "Name", "UAN", "ESIC IP", "Paid days", "Daily wage (basic+DA)", "Basic+DA earned", "Allowances",
        "OT hours", "OT pay", "Gross", "EPF wages", "EPF (employee)", "ESI (employee)", "Net pay",
        "EPS (employer)", "EPF diff (employer)", "ESI (employer)",
    ])
    for r in rows:
        w = r.worker
        writer.writerow([_cell(x) for x in (
            w.name, w.uan or "", w.esic_ip or "", w.paid_days, w.daily_wage, r.basic_da, w.allowances,
            w.ot_hours, r.ot_pay, r.gross, r.epf_wages, r.epf_employee, r.esi_employee, r.net_pay,
            r.eps_employer, r.epf_employer_diff, r.esi_employer,
        )])
    return out.getvalue()


# ---------- CSV input ----------

_WAGE_HEADERS = {
    "name": {"name", "worker name", "employee name", "member name", "worker"},
    "uan": {"uan", "uan no", "uan number"},
    "esic_ip": {"esic ip", "esic no", "esic number", "ip number", "esic", "ip no"},
    "paid_days": {"paid days", "days", "days worked", "present days", "days paid"},
    "daily_wage": {"daily wage", "daily rate", "rate", "wage per day", "daily wages"},
    "allowances": {"allowances", "allowance", "other allowances"},
    "ot_hours": {"ot hours", "overtime hours", "ot"},
}


def _canon(header: str, table: dict[str, set[str]]) -> str | None:
    h = re.sub(r"\s+", " ", header.strip().lower().replace("_", " "))
    return next((k for k, names in table.items() if h in names), None)


def _num(raw: str) -> str:
    return re.sub(r"(?i)^\s*(₹|rs\.?|inr)\s*", "", raw).replace(",", "").replace(" ", "")


def parse_wage_csv(text: str) -> tuple[list[WorkerRow], list[RowError]]:
    """All rows or none: the caller should build nothing when errors is non-empty."""
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
    try:
        header = next(reader, None)
    except csv.Error:
        return [], [RowError(1, "The header row is far too long, or this is not a valid CSV file.")]
    if not header:
        return [], [RowError(1, "The file is empty.")]
    cols = [_canon(h, _WAGE_HEADERS) for h in header]
    for need in ("name", "paid_days", "daily_wage"):
        if need not in cols:
            return [], [RowError(1, f"Missing column: {need.replace('_', ' ')}")]
    for canon in {c for c in cols if c}:
        if cols.count(canon) > 1:
            return [], [RowError(1, f"Two columns mean {canon.replace('_', ' ')}; keep only one.")]
    rows: list[WorkerRow] = []
    errors: list[RowError] = []
    count = 0
    while True:
        try:
            cells = next(reader)
        except StopIteration:
            break
        except csv.Error:
            return [], [RowError(reader.line_num, "A cell is far too long, or this is not a valid CSV file.")]
        if not any(c.strip() for c in cells):
            continue
        count += 1
        if count > MAX_ROWS:
            return [], [RowError(reader.line_num, f"Too many rows: the limit is {MAX_ROWS}.")]
        values = {c: v.strip() for c, v in zip(cols, cells) if c and v.strip()}
        try:
            data: dict[str, object] = {k: values.get(k) for k in ("name", "uan", "esic_ip")}
            data["name"] = data["name"] or ""
            days = values.get("paid_days", "")
            if not days.isdigit():
                raise ValueError(f"paid days: '{days}' is not a whole number")
            data["paid_days"] = int(days)
            for k in ("daily_wage", "allowances", "ot_hours"):
                if k in values:
                    try:
                        data[k] = Decimal(_num(values[k]))
                    except InvalidOperation:
                        raise ValueError(f"{k.replace('_', ' ')}: '{values[k]}' is not a number") from None
            if "daily_wage" not in data:
                raise ValueError("daily wage is missing")
            rows.append(WorkerRow(**data))
        except ValidationError as exc:
            first = exc.errors()[0]
            field_name = ".".join(str(p) for p in first["loc"]).replace("_", " ")
            msg = str(first["msg"]).replace("Value error, ", "")
            errors.append(RowError(reader.line_num, f"{field_name}: {msg}" if field_name else msg))
        except ValueError as exc:
            errors.append(RowError(reader.line_num, str(exc)))
    return rows, errors


def parse_muster_csv(text: str) -> list[tuple[str, str | None]]:
    """Muster roll: name (required) and UAN (optional). Raises PackError if unusable."""
    reader = csv.reader(io.StringIO(text.lstrip("\ufeff")))
    try:
        header = next(reader, None) or []
        cols = [_canon(h, {"name": _WAGE_HEADERS["name"], "uan": _WAGE_HEADERS["uan"]}) for h in header]
        if "name" not in cols:
            raise PackError("The muster roll needs a name column.")
        out: list[tuple[str, str | None]] = []
        for cells in reader:
            values = {c: v.strip() for c, v in zip(cols, cells) if c and v.strip()}
            name, uan = values.get("name"), values.get("uan")
            if not name:
                continue
            if re.search(r"[\x00-\x08\x0a-\x1f\x7f]", name):
                raise PackError(f"Muster roll line {reader.line_num}: the name contains control characters.")
            if uan is not None and not re.fullmatch(r"\d{12}", uan):
                raise PackError(f"Muster roll line {reader.line_num}: UAN must be 12 digits.")
            out.append((" ".join(name.split()), uan))
            if len(out) > MAX_ROWS:
                raise PackError(f"The muster roll has more than {MAX_ROWS} rows.")
    except csv.Error:
        raise PackError("The muster roll has a cell that is far too long, or is not a valid CSV file.") from None
    return out


def format_month(year: int, month: int) -> str:
    return f"{calendar.month_name[month]} {year}"


__all__ = [
    "Pack", "PackError", "PackRow", "WorkerRow", "build_pack", "default_labour_params",
    "format_day", "format_month", "load_labour_params", "parse_muster_csv", "parse_wage_csv",
]
