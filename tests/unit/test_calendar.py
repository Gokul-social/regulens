from datetime import date, datetime, timezone

from src.business.demo import DEMO_PROFILE
from src.compliance.calendar import upcoming
from src.compliance.clock import today_ist
from src.compliance.obligations import load_obligations


def test_today_ist_crosses_midnight():
    assert today_ist(datetime(2026, 11, 13, 19, 30, tzinfo=timezone.utc)) == date(2026, 11, 14)


def test_today_ist_zero_arg_returns_date():
    assert isinstance(today_ist(), date)


def test_upcoming_demo_nov_2026():
    items = upcoming(DEMO_PROFILE, load_obligations(), date(2026, 11, 14), days=30)
    found = {(i.obligation_id, i.due_date) for i in items}
    assert ("gstr3b_monthly", date(2026, 11, 20)) in found
    assert ("epf_monthly", date(2026, 11, 15)) in found
    assert ("tds_deposit", date(2026, 12, 7)) in found
    assert ("gstr1_monthly", date(2026, 11, 11)) not in found
    assert ("epf_monthly", date(2026, 12, 15)) not in found
    assert [(i.due_date, i.name) for i in items] == sorted((i.due_date, i.name) for i in items)
    assert all(date(2026, 11, 14) <= i.due_date <= date(2026, 12, 14) for i in items)
