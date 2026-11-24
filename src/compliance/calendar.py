"""Compliance calendar: which dated obligations fall due for a business soon."""

from __future__ import annotations

from datetime import date, timedelta

from src.business.models import BusinessProfile
from src.compliance.due_dates import DueItem, due_dates
from src.compliance.obligations import Obligation, applies

__all__ = ["DueItem", "upcoming"]


def upcoming(
    profile: BusinessProfile, obligations: list[Obligation], today: date, days: int = 30
) -> list[DueItem]:
    """Items due in [today, today + days] for obligations that apply, sorted by (due_date, name)."""
    end = today + timedelta(days=days)
    items = [item for ob in obligations if applies(ob, profile) for item in due_dates(ob, today, end)]
    return sorted(items, key=lambda i: (i.due_date, i.name))
