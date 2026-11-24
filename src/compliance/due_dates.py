"""Deterministic due-date engine: expands an Obligation's schedule into dated items.

Pure date maths (stdlib only); no DB, no LLM. Indian FY N-(N+1) runs 1 Apr N to 31 Mar N+1.
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass
from datetime import date

from src.compliance.obligations import (
    AnnualDatesSchedule,
    MonthlySchedule,
    Obligation,
    QuarterlySchedule,
)


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


@dataclass(frozen=True)
class DueItem:
    obligation_id: str
    name: str
    due_date: date
    period_label: str
    confidence: str
    note: str
    source_url: str


def _clamped(year: int, month: int, day: int) -> date:
    return date(year, month, min(day, calendar.monthrange(year, month)[1]))


def _next_month(year: int, month: int) -> tuple[int, int]:
    return (year + 1, 1) if month == 12 else (year, month + 1)


def _fy_start_year(d: date) -> int:
    return d.year if d.month >= 4 else d.year - 1


def _fy_label(start_year: int) -> str:
    return f"FY{start_year}-{(start_year + 1) % 100:02d}"


def _monthly(s: MonthlySchedule, start: date, end: date) -> list[tuple[date, str]]:
    out: list[tuple[date, str]] = []
    for year in range(start.year - 1, end.year + 1):
        for month in range(1, 13):
            if s.period_months is not None and month not in s.period_months:
                continue
            override = (s.overrides or {}).get(str(month))
            if override is not None:
                o_month, o_day = (int(p) for p in override.split("-"))
                due = _clamped(year + (1 if o_month < month else 0), o_month, o_day)
            else:
                due_year, due_month = _next_month(year, month)
                due = _clamped(due_year, due_month, s.day)
            out.append((due, f"{_MONTHS[month - 1]} {year}"))
    return out


def _quarterly(s: QuarterlySchedule, start: date, end: date) -> list[tuple[date, str]]:
    out: list[tuple[date, str]] = []
    # quarter-end month -> (quarter number, FY start year offset from the calendar year)
    quarter_ends = {6: (1, 0), 9: (2, 0), 12: (3, 0), 3: (4, -1)}
    for year in range(start.year - 1, end.year + 1):
        for q_end_month, (quarter, fy_shift) in quarter_ends.items():
            due_year, due_month = _next_month(year, q_end_month)
            due = _clamped(due_year, due_month, s.day)
            out.append((due, f"Q{quarter} {_fy_label(year + fy_shift)}"))
    return out


def _annual(s: AnnualDatesSchedule, start: date, end: date) -> list[tuple[date, str]]:
    out: list[tuple[date, str]] = []
    for year in range(start.year - 1, end.year + 2):
        for ad in s.dates:
            month, day = (int(p) for p in ad.md.split("-"))
            due = _clamped(year, month, day)
            fy = _fy_label(_fy_start_year(due) + ad.fy_offset)
            out.append((due, f"{ad.label} {fy}" if ad.label else fy))
    return out


def due_dates(ob: Obligation, start: date, end: date) -> list[DueItem]:
    """Due items whose final due date lies in [start, end] and the obligation's effective window."""
    s = ob.schedule
    if isinstance(s, MonthlySchedule):
        candidates = _monthly(s, start, end)
    elif isinstance(s, QuarterlySchedule):
        candidates = _quarterly(s, start, end)
    else:
        candidates = _annual(s, start, end)

    items: dict[tuple[date, str], DueItem] = {}
    for due, label in candidates:
        due = ob.extensions.get(label, due)
        if not (start <= due <= end):
            continue
        if due < ob.effective_from or (ob.effective_to is not None and due > ob.effective_to):
            continue
        items[(due, label)] = DueItem(
            obligation_id=ob.id,
            name=ob.name,
            due_date=due,
            period_label=label,
            confidence=ob.confidence,
            note=ob.note,
            source_url=ob.source_url,
        )
    return sorted(items.values(), key=lambda i: (i.due_date, i.obligation_id, i.period_label))
