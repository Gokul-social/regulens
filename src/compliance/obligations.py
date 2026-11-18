"""Versioned compliance obligations (rule rows in JSON) and pure applicability logic.

Rows are edited through git commits and PRs; there is no DB editor. No LLM is used here.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field, ValidationError, field_validator, model_validator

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


def _check_day(v: int) -> int:
    if not 1 <= v <= 31:
        raise ValueError(f"day must be 1-31, got {v}")
    return v


class MonthlySchedule(BaseModel):
    """Due on `day` of the month after the period month."""

    kind: Literal["monthly"]
    day: int
    period_months: list[int] | None = None

    @field_validator("day")
    @classmethod
    def _valid_day(cls, v: int) -> int:
        return _check_day(v)

    @field_validator("period_months")
    @classmethod
    def _valid_period_months(cls, v: list[int] | None) -> list[int] | None:
        if v is not None and not all(1 <= m <= 12 for m in v):
            raise ValueError("period_months items must be 1-12")
        return v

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

    @field_validator("day")
    @classmethod
    def _valid_day(cls, v: int) -> int:
        return _check_day(v)


class AnnualDate(BaseModel):
    md: str  # "MM-DD"
    fy_offset: int = 0  # -1: the due date belongs to the previous FY
    label: str | None = None  # distinguishes several dates in one FY, e.g. "Q1"

    @field_validator("md")
    @classmethod
    def _valid_md(cls, v: str) -> str:
        return _check_md(v)


class AnnualDatesSchedule(BaseModel):
    kind: Literal["annual_dates"]
    dates: list[AnnualDate]

    @model_validator(mode="after")
    def _labels_for_multiple_dates(self) -> AnnualDatesSchedule:
        if len(self.dates) > 1:
            labels = [d.label for d in self.dates]
            if not all(labels) or len(set(labels)) != len(labels):
                raise ValueError("annual_dates with several dates need unique non-empty labels")
        return self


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


_BOOL_KEYS = {"gst_registered", "tds_deductor", "tax_audit_required"}
_STR_KEYS = {"gst_scheme", "state"}
_INT_KEYS = {"turnover_above_inr", "min_employees"}


def _valid_applies_if_value(key: str, value: object) -> bool:
    if key in _BOOL_KEYS:
        return isinstance(value, bool)
    if key in _STR_KEYS:
        return isinstance(value, str)
    if key in _INT_KEYS:
        return isinstance(value, int) and not isinstance(value, bool)
    if key == "legal_form_in":
        return isinstance(value, list) and all(isinstance(v, str) for v in value)
    return True


def load_obligations(path: Path = DEFAULT_RULES_PATH) -> list[Obligation]:
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    obligations: list[Obligation] = []
    seen: set[str] = set()
    for row in rows:
        try:
            ob = Obligation.model_validate(row)
        except ValidationError as exc:
            raise ValueError(f"obligation {row.get('id')!r} invalid: {exc}") from exc
        if ob.id in seen:
            raise ValueError(f"duplicate obligation id: {ob.id}")
        seen.add(ob.id)
        for key in ob.applies_if:
            if key not in ALLOWED_APPLIES_IF_KEYS:
                raise ValueError(f"obligation {ob.id}: unknown applies_if key {key!r}")
            if not _valid_applies_if_value(key, ob.applies_if[key]):
                raise ValueError(f"obligation {ob.id}: applies_if {key!r} has wrong value type {ob.applies_if[key]!r}")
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
