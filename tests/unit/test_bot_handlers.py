from datetime import date, datetime, timezone

from src.ask.service import AskResult, AskUnavailable
from src.bot.handlers import handle_update
from src.bot.messages import (
    ASK_UNAVAILABLE_TEXT,
    REDACTION_NOTE,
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


def _send(engine, text, chat=CHAT, ask=None, limit=20, today=TODAY):
    ch = FakeChannel()
    handle_update(_msg(text, chat), engine, ch, load_obligations(), today, ask=ask, ask_daily_limit=limit)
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


class _Ask:
    def __init__(self, answer="ITC is allowed.\n\nConfirm with your CA."):
        self.questions = []
        self.answer = answer

    def __call__(self, question):
        self.questions.append(question)
        return AskResult(answer=self.answer, sources=[])


def _unavailable(question):
    raise AskUnavailable("llm is not configured")


@requires_postgres
def test_question_scrubbed_before_backend(pg_engine):
    _link(pg_engine)
    ask = _Ask()
    q = "My GSTIN 33AAAAA0000A1Z5, phone 9876543210 — is ITC on welding rods allowed?"
    sent = _send(pg_engine, q, ask=ask)
    (seen,) = ask.questions
    assert "33AAAAA0000A1Z5" not in seen and "9876543210" not in seen
    assert "[GSTIN]" in seen and "[PHONE]" in seen
    assert any(REDACTION_NOTE in text for _, text in sent)
    assert sent[-1][1].endswith(CA_FOOTER) and sum(t.count(CA_FOOTER) for _, t in sent) == 1


@requires_postgres
def test_business_name_scrubbed(pg_engine):
    _link(pg_engine)
    from src.business.repo import get_business, list_user_names

    profile = get_business(pg_engine, 1)
    user_name = list_user_names(pg_engine, 1)[0]
    ask = _Ask()
    _send(pg_engine, f"Does {profile.name} owe GST? Ask {user_name} too.", ask=ask)
    (seen,) = ask.questions
    assert profile.name not in seen and user_name not in seen


@requires_postgres
def test_unlinked_chat_cannot_ask(pg_engine):
    ask = _Ask()
    assert _send(pg_engine, "what is GST?", ask=ask) == [(CHAT, NOT_LINKED_TEXT)]
    assert ask.questions == []


@requires_postgres
def test_unavailable_reply_and_no_quota_used(pg_engine):
    from src.business.repo import count_asks_today

    _link(pg_engine)
    assert _send(pg_engine, "what is GST?", ask=_unavailable) == [(CHAT, ASK_UNAVAILABLE_TEXT)]
    assert _send(pg_engine, "what is GST?", ask=None) == [(CHAT, ASK_UNAVAILABLE_TEXT)]
    assert count_asks_today(pg_engine, 1, TODAY) == 0


@requires_postgres
def test_ask_log_stores_no_question_text(pg_engine):
    from sqlalchemy import text

    _link(pg_engine)
    _send(pg_engine, "PAN ABCDE1234F, what is GST?", ask=_Ask())
    with pg_engine.connect() as conn:
        cols = [c for c in conn.execute(text("SELECT * FROM ask_log")).keys()]
        row = conn.execute(text("SELECT redaction_count FROM ask_log")).one()
    assert row.redaction_count == 1
    assert cols == ["id", "business_id", "user_id", "ist_date", "redaction_count", "created_at"]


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


@requires_postgres
def test_end_to_end_nothing_raw_reaches_embeddings_reranker_or_llm(pg_engine, monkeypatch):
    import src.ask.service as ask_service
    from src.ask.service import make_ask
    from src.business.repo import get_business
    from src.common.models import RankedResult, SearchResult
    from src.config import Settings
    from tests.fakes import FakeChatModel, FakeEmbeddings

    _link(pg_engine)
    business = get_business(pg_engine, 1).name
    seen: list[str] = []

    class _Embeddings(FakeEmbeddings):
        def embed_query(self, text):
            seen.append(text)
            return super().embed_query(text)

    class _Reranker:
        def rerank(self, query, candidates, *, top_n=5):
            seen.append(query)
            return [RankedResult(id=c.id, content=c.content, metadata=c.metadata,
                                 relevance_score=1.0, citation=c.id) for c in candidates]

    def fake_search(engine, embeddings, query, *, top_k, top_n, filters=None, as_of=None):
        embeddings.embed_query(query)  # what the real hybrid_search does first
        return [SearchResult(id="s1", content="Made-up rule text.", metadata={"citation": "Sec 1"},
                             score=0.9, rank=1)]

    llm = FakeChatModel(responder=lambda messages: (
        seen.append("\n".join(str(m.content) for m in messages)) or "ITC is allowed.\n\nConfirm with your CA."
    ))
    monkeypatch.setattr(ask_service, "hybrid_search", fake_search)
    ask = make_ask(pg_engine, _Embeddings(), _Reranker(), llm, Settings())

    q = f"{business} PAN ABCDE1234F phone 9876543210 udyam-tn-01-1234567: is ITC allowed?"
    sent = _send(pg_engine, q, ask=ask)
    assert len(seen) >= 3  # embeddings, reranker and llm all ran
    for text in seen:
        for raw in (business, "ABCDE1234F", "9876543210", "1234567"):
            assert raw not in text
    assert any("ITC is allowed." in t for _, t in sent)
