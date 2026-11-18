from datetime import date, datetime, timezone

from src.bot.handlers import handle_update
from src.bot.messages import (
    ASK_COMING_SOON_TEXT,
    CA_FOOTER,
    HELP_TEXT,
    LINKED_OK_TEXT,
    NOT_LINKED_TEXT,
)
from src.business.demo import seed_demo_business
from src.business.repo import find_user_by_chat, issue_link_code
from src.compliance.obligations import load_obligations
from tests.conftest import requires_postgres
from tests.fakes import FakeChannel

TODAY = date(2026, 11, 14)
CHAT = 777


def _msg(text, chat=CHAT):
    return {"update_id": 1, "message": {"chat": {"id": chat}, "text": text}}


def _send(engine, text, chat=CHAT):
    ch = FakeChannel()
    handle_update(_msg(text, chat), engine, ch, load_obligations(), TODAY)
    return ch.sent


def _link(engine):
    seed_demo_business(engine)
    code = issue_link_code(engine, 1, datetime.now(timezone.utc))
    _send(engine, f"/start {code}")


@requires_postgres
def test_start_with_valid_code_links(pg_engine):
    seed_demo_business(pg_engine)
    code = issue_link_code(pg_engine, 1, datetime.now(timezone.utc))
    assert _send(pg_engine, f"/start {code}") == [(CHAT, LINKED_OK_TEXT)]
    assert find_user_by_chat(pg_engine, CHAT) is not None


@requires_postgres
def test_start_with_bad_code(pg_engine):
    seed_demo_business(pg_engine)
    assert _send(pg_engine, "/start NOPE1234") == [(CHAT, NOT_LINKED_TEXT)]
    assert find_user_by_chat(pg_engine, CHAT) is None


@requires_postgres
def test_start_without_code(pg_engine):
    assert _send(pg_engine, "/start") == [(CHAT, NOT_LINKED_TEXT)]


@requires_postgres
def test_due_for_linked_owner_lists_items(pg_engine):
    _link(pg_engine)
    ((chat, reply),) = _send(pg_engine, "/due")
    assert chat == CHAT and "GSTR-3B" in reply and reply.endswith(CA_FOOTER)


@requires_postgres
def test_due_with_bot_suffix_and_whitespace(pg_engine):
    _link(pg_engine)
    ((_, reply),) = _send(pg_engine, "  /due@DemoBot  ")
    assert "GSTR-3B" in reply


@requires_postgres
def test_unlinked_chat_due_gets_link_instructions_only(pg_engine):
    seed_demo_business(pg_engine)
    ((_, reply),) = _send(pg_engine, "/due")
    assert reply == NOT_LINKED_TEXT
    assert not any(o.name in reply for o in load_obligations())


@requires_postgres
def test_help_works_unlinked_and_linked(pg_engine):
    assert _send(pg_engine, "/help") == [(CHAT, HELP_TEXT)]
    _link(pg_engine)
    assert _send(pg_engine, "/help") == [(CHAT, HELP_TEXT)]


@requires_postgres
def test_free_text_linked_gets_coming_soon(pg_engine):
    _link(pg_engine)
    assert _send(pg_engine, "what is GST?") == [(CHAT, ASK_COMING_SOON_TEXT)]


@requires_postgres
def test_free_text_unlinked_gets_not_linked(pg_engine):
    assert _send(pg_engine, "what is GST?") == [(CHAT, NOT_LINKED_TEXT)]


@requires_postgres
def test_linked_user_with_missing_business_gets_not_linked(pg_engine, monkeypatch):
    _link(pg_engine)
    monkeypatch.setattr("src.bot.handlers.get_business", lambda engine, business_id: None)
    assert _send(pg_engine, "/due") == [(CHAT, NOT_LINKED_TEXT)]


@requires_postgres
def test_update_without_text_ignored(pg_engine):
    ch = FakeChannel()
    for upd in ({"update_id": 1}, {"message": {"chat": {"id": 1}}}, {"message": {"text": "/due"}}):
        handle_update(upd, pg_engine, ch, load_obligations(), TODAY)
    assert ch.sent == []


@requires_postgres
def test_linked_user_start_without_code_is_told_already_linked(pg_engine):
    _link(pg_engine)
    assert _send(pg_engine, "/start") == [(CHAT, LINKED_OK_TEXT)]


@requires_postgres
def test_linked_user_start_with_bad_code_is_not_told_unlinked(pg_engine):
    _link(pg_engine)
    assert _send(pg_engine, "/start BADCODE") == [(CHAT, LINKED_OK_TEXT)]
    assert find_user_by_chat(pg_engine, CHAT) is not None


@requires_postgres
def test_start_code_is_normalised(pg_engine):
    seed_demo_business(pg_engine)
    code = issue_link_code(pg_engine, 1, datetime.now(timezone.utc))
    assert _send(pg_engine, f"/start {code.lower()}") == [(CHAT, LINKED_OK_TEXT)]
