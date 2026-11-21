import json

import httpx
import pytest
from fastapi.testclient import TestClient

from src.api.main import AppDependencies, create_app
from src.bot.channel import TelegramChannel, TelegramSendError
from src.bot.poll import backoff_seconds, poll_once
from src.config import Settings
from tests.fakes import FakeChannel

UPDATE = {"update_id": 1, "message": {"chat": {"id": 5}, "text": "/help"}}


HOOK = "/telegram/webhook"


def _h(secret):
    return {"X-Telegram-Bot-Api-Secret-Token": secret}


def _client(secret, channel=None) -> TestClient:
    deps = AppDependencies(
        engine=None,
        embeddings=None,
        llm=None,
        reranker=None,
        settings=Settings(telegram_webhook_secret=secret),
        channel=channel,
    )
    return TestClient(create_app(deps))


def test_webhook_wrong_secret_403():
    fake = FakeChannel()
    with _client("right", fake) as c:
        r = c.post(HOOK, json=UPDATE, headers=_h("wrong"))
    assert r.status_code == 403
    assert fake.sent == []


def test_webhook_missing_header_403():
    fake = FakeChannel()
    with _client("right", fake) as c:
        assert c.post(HOOK, json=UPDATE).status_code == 403
        assert c.post("/telegram/webhook/right", json=UPDATE).status_code in (404, 405)
    assert fake.sent == []


def test_webhook_disabled_when_secret_unset():
    fake = FakeChannel()
    with _client(None, fake) as c:
        assert c.post(HOOK, json=UPDATE, headers=_h("anything")).status_code == 403
        assert c.post(HOOK, json=UPDATE).status_code == 403
    assert fake.sent == []


def test_webhook_right_secret_handles_update():
    fake = FakeChannel()
    with _client("right", fake) as c:
        r = c.post(HOOK, json=UPDATE, headers=_h("right"))
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert fake.sent and fake.sent[0][0] == 5


def test_webhook_503_without_channel():
    with _client("right", None) as c:
        assert c.post(HOOK, json=UPDATE, headers=_h("right")).status_code == 503


def test_telegram_channel_send_posts_plain_text():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"ok": True})

    channel = TelegramChannel("TOK", client=httpx.Client(transport=httpx.MockTransport(handler)))
    channel.send(42, "hello")
    assert seen[0].url.path == "/botTOK/sendMessage"
    assert json.loads(seen[0].content) == {"chat_id": 42, "text": "hello"}


def test_poll_once_handles_updates_and_returns_next_offset():
    seen_params = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_params.append(dict(request.url.params))
        assert request.url.path == "/botTOK/getUpdates"
        return httpx.Response(200, json={"ok": True, "result": [{"update_id": 7}, {"update_id": 9}]})

    handled = []
    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert poll_once(client, "TOK", 5, handled.append) == 10
    assert [u["update_id"] for u in handled] == [7, 9]
    assert seen_params[0] == {"timeout": "30", "offset": "5"}


def test_poll_once_no_updates_keeps_offset():
    client = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"ok": True, "result": []}))
    )
    assert poll_once(client, "TOK", 5, lambda u: None) == 5


def test_telegram_send_error_does_not_leak_token():
    channel = TelegramChannel(
        "SECRETTOK",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(403))),
    )
    with pytest.raises(TelegramSendError) as info:
        channel.send(1, "x")
    assert "SECRETTOK" not in str(info.value)
    assert "403" in str(info.value)
    assert info.value.__cause__ is None


def test_telegram_transport_error_does_not_leak_token():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("failed for " + str(request.url))

    channel = TelegramChannel("SECRETTOK", client=httpx.Client(transport=httpx.MockTransport(boom)))
    with pytest.raises(TelegramSendError) as info:
        channel.send(1, "x")
    assert "SECRETTOK" not in str(info.value)


def test_poll_once_failure_raises_token_free_error():
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(502)))
    with pytest.raises(TelegramSendError) as info:
        poll_once(client, "SECRETTOK", None, lambda u: None)
    assert "SECRETTOK" not in str(info.value)


def test_logging_helper_keeps_token_out_of_logs(caplog):
    import logging

    from src.bot.channel import configure_logging

    configure_logging()
    logging.getLogger().setLevel(logging.INFO)
    channel = TelegramChannel(
        "SECRETTOK",
        client=httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={}))),
    )
    with caplog.at_level(logging.INFO):
        channel.send(1, "x")
    assert "SECRETTOK" not in caplog.text


def test_backoff_no_overflow():
    assert backoff_seconds(5000) == 30.0


def test_backoff_grows_and_caps():
    assert [backoff_seconds(n) for n in (1, 2, 3)] == [2.0, 4.0, 8.0]
    assert backoff_seconds(50) == 30.0


class _RaisingChannel:
    def send(self, chat_id: int, text: str) -> None:
        raise TelegramSendError("HTTP 403")


def test_webhook_returns_ok_when_reply_send_fails():
    with _client("right", _RaisingChannel()) as c:
        r = c.post(HOOK, json=UPDATE, headers=_h("right"))
    assert r.status_code == 200 and r.json() == {"ok": True}


def test_webhook_returns_before_processing(monkeypatch):
    from fastapi import BackgroundTasks

    import src.api.telegram_route as route

    scheduled = []
    ran = []
    monkeypatch.setattr(route, "_process", lambda update, deps: ran.append(update))
    monkeypatch.setattr(BackgroundTasks, "add_task", lambda self, fn, *a, **k: scheduled.append((fn, a)))
    with _client("right", FakeChannel()) as c:
        r = c.post(HOOK, json=UPDATE, headers=_h("right"))
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert ran == []  # not run inline: only scheduled
    assert len(scheduled) == 1 and scheduled[0][0] is route._process


def test_webhook_background_swallows_unexpected_errors(monkeypatch, caplog):
    import src.api.telegram_route as route

    def boom(*a, **k):
        raise RuntimeError("secret question text")

    monkeypatch.setattr(route, "handle_update", boom)
    with caplog.at_level("ERROR"):
        with _client("right", FakeChannel()) as c:
            r = c.post(HOOK, json=UPDATE, headers=_h("right"))
    assert r.status_code == 200
    assert "RuntimeError" in caplog.text and "secret question text" not in caplog.text


def test_poll_handler_passes_ask_and_configured_limit(monkeypatch):
    import src.bot.poll as poll

    calls = []
    monkeypatch.setattr(poll, "handle_update", lambda *a, **k: calls.append((a, k)))
    deps = AppDependencies(
        engine="ENGINE", embeddings=None, llm=None, reranker=None, settings=Settings(ask_daily_limit=7)
    )
    poll.build_update_handler(deps, "CHANNEL")({"update_id": 1})
    (args, kwargs), = calls
    assert args[:3] == ({"update_id": 1}, "ENGINE", "CHANNEL")
    assert callable(kwargs["ask"]) and kwargs["ask_daily_limit"] == 7
