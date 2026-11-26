"""GST rates for the contractor's service types, as dated rows (data, not code)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from functools import lru_cache
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "rules" / "gst_service_rates_in.json"
_CONFIDENCE = {"verified_primary", "secondary_only", "conflicting"}


@dataclass(frozen=True)
class RatePeriod:
    start: date
    to: date | None  # inclusive; None = still in force
    rate: Decimal


@dataclass(frozen=True)
class ServiceRate:
    key: str
    label: str
    sac: str
    guide: str
    periods: tuple[RatePeriod, ...]
    confidence: str
    source_url: str
    note: str


def load_service_rates(path: Path = DEFAULT_PATH) -> dict[str, ServiceRate]:
    raw = json.loads(Path(path).read_text())
    out: dict[str, ServiceRate] = {}
    for key, row in raw.items():
        periods = tuple(
            RatePeriod(
                date.fromisoformat(p["from"]),
                date.fromisoformat(p["to"]) if p["to"] else None,
                Decimal(p["rate"]),
            )
            for p in row["periods"]
        )
        if not periods:
            raise ValueError(f"{key}: no rate periods")
        for a, b in zip(periods, periods[1:]):
            if a.to is None or b.start != a.to + timedelta(days=1):
                raise ValueError(f"{key}: rate periods must be contiguous and in order")
        if periods[-1].to is not None:
            raise ValueError(f"{key}: the last period must be open-ended")
        if row["confidence"] not in _CONFIDENCE or not row["source_url"].startswith("https://"):
            raise ValueError(f"{key}: bad confidence or source_url")
        if not (row["sac"].isdigit() and len(row["sac"]) == 4):
            raise ValueError(f"{key}: SAC heading must be 4 digits")
        out[key] = ServiceRate(key, row["label"], row["sac"], row["guide"], periods,
                               row["confidence"], row["source_url"], row.get("note", ""))
    return out


@lru_cache(maxsize=1)
def default_service_rates() -> dict[str, ServiceRate]:
    return load_service_rates()


def period_index(service: ServiceRate, day: date) -> int | None:
    for i, p in enumerate(service.periods):
        if p.start <= day and (p.to is None or day <= p.to):
            return i
    return None


def rate_on(service: ServiceRate, day: date) -> Decimal | None:
    i = period_index(service, day)
    return None if i is None else service.periods[i].rate
