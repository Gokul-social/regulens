"""The one place that decides what "today" means: Asia/Kolkata, never server UTC."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")


def today_ist(now: datetime | None = None) -> date:
    """Today's date in IST. Pass a tz-aware `now` to convert it instead of reading the clock."""
    if now is None:
        return datetime.now(IST).date()
    return now.astimezone(IST).date()
