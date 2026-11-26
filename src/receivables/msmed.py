"""MSMED Act 2006 late-payment maths. Pure functions: no DB, no LLM.

- s.15: the buyer pays on the date agreed in writing, which can never be more
  than 45 days from the day of acceptance. With no written agreement, payment
  is due before the "appointed day" (s.2(b)): the day after 15 days from
  acceptance. "From" excludes the first day, so with acceptance on day D the
  last day to pay is D + 15 (or D + agreed days, capped at D + 45).
- s.16: on late payment the buyer owes compound interest with monthly rests,
  from the day after that last day, at three times the RBI Bank Rate.

The law does not say how to treat a part month or a Bank Rate change. Here a
part month is pro-rated by its days, and each monthly rest uses the Bank Rate
in force on the day that month starts. The result is an estimate for the
owner, who should confirm it with a CA.
"""

from __future__ import annotations

import calendar
import json
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

DEFAULT_BANK_RATE_PATH = Path(__file__).parent / "rules" / "bank_rate_in.json"
NO_AGREEMENT_DAYS = 15
MAX_AGREED_DAYS = 45
_CONFIDENCE = {"verified_primary", "secondary_only", "conflicting"}
_PAISA = Decimal("0.01")


@dataclass(frozen=True)
class BankRate:
    effective_from: date | None  # None: applies before the next row; start date not verified
    rate_pct: Decimal
    confidence: str
    source_url: str
    note: str


@dataclass(frozen=True)
class DueTerms:
    due_date: date  # last day to pay without interest
    term_days: int
    capped: bool  # the agreed term was over 45 days and the law cut it to 45


@dataclass(frozen=True)
class InterestResult:
    interest: Decimal  # rupees, rounded to the paisa
    days_late: int
    start: date | None  # first day interest runs
    rates_used: tuple[BankRate, ...]
    rate_unverified: bool  # some month used a Bank Rate row with no verified start date


def load_bank_rates(path: Path = DEFAULT_BANK_RATE_PATH) -> list[BankRate]:
    rows = json.loads(Path(path).read_text())
    rates: list[BankRate] = []
    for i, row in enumerate(rows):
        raw_from = row["effective_from"]
        if raw_from is None and i != 0:
            raise ValueError("only the first Bank Rate row may have no effective_from")
        if raw_from is not None and i == 0:
            raise ValueError("the first Bank Rate row must have effective_from null")
        rate = Decimal(str(row["rate_pct"]))
        if not Decimal("0") < rate < Decimal("20"):
            raise ValueError(f"implausible Bank Rate {rate}")
        if row["confidence"] not in _CONFIDENCE:
            raise ValueError(f"bad confidence {row['confidence']!r}")
        if not str(row["source_url"]).startswith("https://"):
            raise ValueError("source_url must be https")
        eff = date.fromisoformat(raw_from) if raw_from else None
        if eff and rates and rates[-1].effective_from and eff <= rates[-1].effective_from:
            raise ValueError("Bank Rate rows must be in increasing date order")
        rates.append(BankRate(eff, rate, row["confidence"], row["source_url"], row.get("note", "")))
    if not rates:
        raise ValueError("no Bank Rate rows")
    return rates


def bank_rate_on(rates: list[BankRate], day: date) -> BankRate:
    current = rates[0]
    for row in rates[1:]:
        if row.effective_from is not None and row.effective_from <= day:
            current = row
    return current


def add_months(start: date, months: int) -> date:
    """Same day-of-month `months` later, clamped to the month's last day."""
    index = start.month - 1 + months
    year, month = start.year + index // 12, index % 12 + 1
    return date(year, month, min(start.day, calendar.monthrange(year, month)[1]))


def payment_due(acceptance: date, agreed_days: int | None) -> DueTerms:
    if agreed_days is None:
        return DueTerms(acceptance + timedelta(days=NO_AGREEMENT_DAYS), NO_AGREEMENT_DAYS, False)
    if agreed_days < 0:
        raise ValueError("agreed_days cannot be negative")
    term = min(agreed_days, MAX_AGREED_DAYS)
    return DueTerms(acceptance + timedelta(days=term), term, agreed_days > MAX_AGREED_DAYS)


def msmed_interest(
    principal: Decimal, due_date: date, until: date, rates: list[BankRate]
) -> InterestResult:
    """Interest owed for payment made on `until` (or still unpaid on `until`)."""
    if principal <= 0:
        raise ValueError("principal must be positive")
    if until <= due_date:
        return InterestResult(Decimal("0.00"), 0, None, (), False)

    start = due_date + timedelta(days=1)
    end = until + timedelta(days=1)  # exclusive: interest covers start .. until
    amount = Decimal(principal)
    used: list[BankRate] = []
    months = 0
    segment_start = start
    while segment_start < end:
        next_rest = add_months(start, months + 1)  # anchored on start, so no day drift
        row = bank_rate_on(rates, segment_start)
        monthly = Decimal(3) * row.rate_pct / Decimal(1200)
        if next_rest <= end:  # a full month: compound
            amount *= 1 + monthly
        else:  # the last, part month: pro-rate by days
            days = Decimal((end - segment_start).days)
            amount *= 1 + monthly * days / Decimal((next_rest - segment_start).days)
        if row not in used:
            used.append(row)
        segment_start = next_rest
        months += 1

    interest = (amount - Decimal(principal)).quantize(_PAISA, rounding=ROUND_HALF_UP)
    return InterestResult(
        interest=interest,
        days_late=(until - due_date).days,
        start=start,
        rates_used=tuple(used),
        rate_unverified=any(r.effective_from is None for r in used),
    )
