"""The one place that decides what "today" means: Asia/Kolkata, never server UTC."""

from __future__ import annotations

from datetime import date, datetime
from zoneinfo import ZoneInfo


def today_ist() -> date:
    return datetime.now(ZoneInfo("Asia/Kolkata")).date()
