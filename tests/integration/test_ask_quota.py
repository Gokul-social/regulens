from datetime import date

from src.ask.service import AskResult
from src.bot.messages import ASK_LIMIT_TEXT
from tests.unit.test_bot_handlers import _link, _send
from tests.conftest import requires_postgres


def _ask(question):
    return AskResult(answer="Fine.", sources=[])


@requires_postgres
def test_quota_blocks_after_limit(pg_engine):
    _link(pg_engine)
    replies = [_send(pg_engine, "what is GST?", ask=_ask, limit=2) for _ in range(3)]
    assert [r[0][1] == ASK_LIMIT_TEXT for r in replies] == [False, False, True]


@requires_postgres
def test_quota_resets_on_ist_date(pg_engine):
    _link(pg_engine)
    for _ in range(2):
        _send(pg_engine, "q?", ask=_ask, limit=2, today=date(2026, 11, 19))
    assert _send(pg_engine, "q?", ask=_ask, limit=2, today=date(2026, 11, 19))[0][1] == ASK_LIMIT_TEXT
    (reply,) = _send(pg_engine, "q?", ask=_ask, limit=2, today=date(2026, 11, 20))
    assert reply[1] != ASK_LIMIT_TEXT
