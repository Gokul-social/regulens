from datetime import date, datetime, timedelta, timezone

from sqlalchemy import text

from src.bot.channel import TelegramSendError
from src.bot.messages import CA_FOOTER, MARKERS
from src.business.demo import DEMO_PROFILE, seed_demo_business
from src.business.repo import create_user, issue_link_code, link_telegram
from src.compliance.alerts import alert_bucket, send_due_alerts
from src.compliance.calendar import upcoming
from src.compliance.obligations import load_obligations
from tests.conftest import requires_postgres
from tests.fakes import FakeChannel

NOW = datetime(2026, 11, 14, 9, 0, tzinfo=timezone.utc)
TODAY = date(2026, 11, 14)


def _link(engine, business_id: int, chat_id: int, name="Owner") -> None:
    uid = create_user(engine, business_id, name, "owner")
    assert link_telegram(engine, issue_link_code(engine, uid, NOW), chat_id, NOW)


def _demo_with_owner(engine) -> int:
    bid = seed_demo_business(engine)
    with engine.connect() as conn:
        uid = conn.execute(text("SELECT id FROM users WHERE business_id=:b"), {"b": bid}).scalar()
    code = issue_link_code(engine, uid, NOW)
    assert link_telegram(engine, code, 111, NOW)
    return bid


@requires_postgres
def test_first_run_sends_one_per_item_in_window(pg_engine):
    _demo_with_owner(pg_engine)
    obs = load_obligations()
    expected = len(upcoming(DEMO_PROFILE, obs, TODAY, days=7))
    assert expected > 0
    ch = FakeChannel()
    assert send_due_alerts(pg_engine, ch, obs, TODAY) == expected
    assert len(ch.sent) == expected
    assert all(chat == 111 for chat, _ in ch.sent)


@requires_postgres
def test_second_run_same_day_sends_nothing(pg_engine):
    _demo_with_owner(pg_engine)
    obs = load_obligations()
    send_due_alerts(pg_engine, FakeChannel(), obs, TODAY)
    ch = FakeChannel()
    assert send_due_alerts(pg_engine, ch, obs, TODAY) == 0
    assert ch.sent == []


@requires_postgres
def test_missed_days_send_tightest_bucket_once(pg_engine):
    _demo_with_owner(pg_engine)
    obs = load_obligations()
    item = upcoming(DEMO_PROFILE, obs, TODAY, days=30)[0]
    key = f"{item.name} ({item.period_label})"
    day7 = item.due_date - timedelta(days=7)
    ch = FakeChannel()
    send_due_alerts(pg_engine, ch, obs, day7)
    assert sum(key in t for _, t in ch.sent) == 1
    ch2 = FakeChannel()
    send_due_alerts(pg_engine, ch2, obs, item.due_date - timedelta(days=1))
    assert sum(key in t for _, t in ch2.sent) == 1
    with pg_engine.connect() as conn:
        buckets = sorted(
            conn.execute(
                text("SELECT bucket FROM alerts_sent WHERE obligation_id=:o AND due_date=:d"),
                {"o": item.obligation_id, "d": item.due_date},
            ).scalars()
        )
    assert buckets == [1, 7]


@requires_postgres
def test_unlinked_business_gets_nothing(pg_engine):
    seed_demo_business(pg_engine)
    ch = FakeChannel()
    assert send_due_alerts(pg_engine, ch, load_obligations(), TODAY) == 0
    assert ch.sent == []


@requires_postgres
def test_alert_text_has_marker_and_footer(pg_engine):
    _demo_with_owner(pg_engine)
    ch = FakeChannel()
    send_due_alerts(pg_engine, ch, load_obligations(), TODAY)
    for _, body in ch.sent:
        assert body.startswith("Reminder: ")
        assert body.endswith("\n" + CA_FOOTER)
    items = upcoming(DEMO_PROFILE, load_obligations(), TODAY, days=7)
    marked = [i for i in items if MARKERS[i.confidence]]
    assert marked, "demo window should contain a non-verified item"
    for i in marked:
        assert any(f"{i.name} ({i.period_label})" in b and MARKERS[i.confidence] in b for _, b in ch.sent)


@requires_postgres
def test_all_linked_users_of_a_business_get_the_alert(pg_engine):
    bid = _demo_with_owner(pg_engine)
    _link(pg_engine, bid, 222, "Accountant")
    obs = load_obligations()
    ch = FakeChannel()
    n = len(upcoming(DEMO_PROFILE, obs, TODAY, days=7))
    assert send_due_alerts(pg_engine, ch, obs, TODAY) == 2 * n
    assert {c for c, _ in ch.sent} == {111, 222}


class _FailsFor(FakeChannel):
    def __init__(self, bad: set[int]) -> None:
        super().__init__()
        self.bad = bad

    def send(self, chat_id: int, text: str) -> None:
        if chat_id in self.bad:
            raise TelegramSendError("HTTP 403")
        super().send(chat_id, text)


@requires_postgres
def test_one_failing_user_does_not_stop_others(pg_engine):
    bid = _demo_with_owner(pg_engine)
    _link(pg_engine, bid, 222, "Accountant")
    obs = load_obligations()
    n = len(upcoming(DEMO_PROFILE, obs, TODAY, days=7))
    ch = _FailsFor({111})
    assert send_due_alerts(pg_engine, ch, obs, TODAY) == n
    assert {c for c, _ in ch.sent} == {222}
    ch2 = FakeChannel()
    assert send_due_alerts(pg_engine, ch2, obs, TODAY) == 0


@requires_postgres
def test_fully_failed_alert_is_retried_next_run(pg_engine):
    _demo_with_owner(pg_engine)
    obs = load_obligations()
    assert send_due_alerts(pg_engine, _FailsFor({111}), obs, TODAY) == 0
    ch = FakeChannel()
    assert send_due_alerts(pg_engine, ch, obs, TODAY) == len(upcoming(DEMO_PROFILE, obs, TODAY, days=7))


def test_alert_bucket_mapping():
    assert [alert_bucket(n) for n in range(-1, 9)] == [None, 0, 1, 3, 3, 7, 7, 7, 7, None]


@requires_postgres
def test_consecutive_days_same_bucket_no_duplicates(pg_engine):
    _demo_with_owner(pg_engine)
    item = upcoming(DEMO_PROFILE, load_obligations(), TODAY, days=30)[0]
    obs = [o for o in load_obligations() if o.id == item.obligation_id]
    due = item.due_date
    expected = {7: 1, 6: 0, 5: 0, 4: 0, 2: 1, 1: 1, 0: 1}
    for offset, n in expected.items():
        ch = FakeChannel()
        got = send_due_alerts(pg_engine, ch, obs, due - timedelta(days=offset))
        assert got == n, f"due-{offset}"
    with pg_engine.connect() as conn:
        buckets = sorted(
            conn.execute(
                text("SELECT bucket FROM alerts_sent WHERE obligation_id=:o AND due_date=:d"),
                {"o": item.obligation_id, "d": due},
            ).scalars()
        )
    assert buckets == [0, 1, 3, 7]
