"""Versioned compliance obligations (rule rows in JSON) and pure applicability logic.

Rows are edited through git commits and PRs; there is no DB editor. No LLM is used here.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, field_validator

from src.business.models import BusinessProfile

DEFAULT_RULES_PATH = Path(__file__).parent / "rules" / "obligations_in.json"

ALLOWED_APPLIES_IF_KEYS = frozenset(
    {
        "gst_registered",
        "gst_scheme",
        "state",
        "turnover_above_inr",
        "min_employees",
        "tds_deductor",
        "tax_audit_required",
        "legal_form_in",
    }
)


def _check_md(value: str) -> str:
    """Require a real "MM-DD" (02-29 allowed)."""
    try:
        month_s, day_s = value.split("-")
        month, day = int(month_s), int(day_s)
        date(2024, month, day)  # 2024 is a leap year, so 02-29 is valid
    except ValueError:
        raise ValueError(f"invalid MM-DD: {value!r}") from None
    if len(month_s) != 2 or len(day_s) != 2:
        raise ValueError(f"invalid MM-DD: {value!r}")
    return value


class MonthlySchedule(BaseModel):
    """Due on `day` of the month after the period month."""

    kind: Literal["monthly"]
    day: int
    period_months: list[int] | None = None
    overrides: dict[str, str] | None = None  # period month number (as string) -> "MM-DD"

    @field_validator("overrides")
    @classmethod
    def _valid_overrides(cls, v: dict[str, str] | None) -> dict[str, str] | None:
        for key, md in (v or {}).items():
            if key not in {str(m) for m in range(1, 13)}:
                raise ValueError(f"override key must be a month number 1-12, got {key!r}")
            _check_md(md)
        return v


class QuarterlySchedule(BaseModel):
    """Due on `day` of the month after the quarter end (Jun, Sep, Dec, Mar)."""

    kind: Literal["quarterly"]
    day: int


class AnnualDate(BaseModel):
    md: str  # "MM-DD"
    fy_offset: int = 0  # -1: the due date belongs to the previous FY

    @field_validator("md")
    @classmethod
    def _valid_md(cls, v: str) -> str:
        return _check_md(v)


class AnnualDatesSchedule(BaseModel):
    kind: Literal["annual_dates"]
    dates: list[AnnualDate]


Schedule = Annotated[MonthlySchedule | QuarterlySchedule | AnnualDatesSchedule, Field(discriminator="kind")]


class Obligation(BaseModel):
    id: str
    name: str
    domain: Literal["gst", "income_tax", "labour", "state"]
    schedule: Schedule
    applies_if: dict
    effective_from: date
    effective_to: date | None = None
    confidence: Literal["verified_primary", "secondary_only", "conflicting"]
    source_url: str
    note: str = ""
    extensions: dict[str, date] = {}  # period_label -> extended due date (CBIC/CBDT extensions)


def load_obligations(path: Path = DEFAULT_RULES_PATH) -> list[Obligation]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    obligations: list[Obligation] = []
    seen: set[str] = set()
    for row in rows:
        ob = Obligation.model_validate(row)
        if ob.id in seen:
            raise ValueError(f"duplicate obligation id: {ob.id}")
        seen.add(ob.id)
        for key in ob.applies_if:
            if key not in ALLOWED_APPLIES_IF_KEYS:
                raise ValueError(f"obligation {ob.id}: unknown applies_if key {key!r}")
        obligations.append(ob)
    return obligations


def applies(ob: Obligation, profile: BusinessProfile) -> bool:
    """True only if every condition in `applies_if` holds; `{}` applies to everyone."""
    for key, want in ob.applies_if.items():
        match key:
            case "gst_registered":
                ok = profile.gst_registered == want
            case "gst_scheme":
                ok = profile.gst_scheme == want
            case "state":
                ok = profile.state == want
            case "turnover_above_inr":
                ok = profile.turnover_inr > want
            case "min_employees":
                ok = profile.employee_count >= want
            case "tds_deductor":
                ok = profile.tds_deductor == want
            case "tax_audit_required":
                ok = profile.tax_audit_required == want
            case "legal_form_in":
                ok = profile.legal_form in want
            case _:
                raise ValueError(f"obligation {ob.id}: unknown applies_if key {key!r}")
        if not ok:
            return False
    return True
