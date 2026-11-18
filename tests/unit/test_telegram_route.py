import json

import httpx
from fastapi.testclient import TestClient

from src.api.main import AppDependencies, create_app
from src.bot.channel import TelegramChannel
from src.bot.poll import poll_once
from src.config import Settings
from tests.fakes import FakeChannel

UPDATE = {"update_id": 1, "message": {"chat": {"id": 5}, "text": "/help"}}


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
        r = c.post("/telegram/webhook/wrong", json=UPDATE)
    assert r.status_code == 403
    assert fake.sent == []


def test_webhook_disabled_when_secret_unset():
    fake = FakeChannel()
    with _client(None, fake) as c:
        assert c.post("/telegram/webhook/anything", json=UPDATE).status_code == 403
        assert c.post("/telegram/webhook/", json=UPDATE).status_code in (403, 404, 405)
    assert fake.sent == []


def test_webhook_right_secret_handles_update():
    fake = FakeChannel()
    with _client("right", fake) as c:
        r = c.post("/telegram/webhook/right", json=UPDATE)
    assert r.status_code == 200 and r.json() == {"ok": True}
    assert fake.sent and fake.sent[0][0] == 5


def test_webhook_503_without_channel():
    with _client("right", None) as c:
        assert c.post("/telegram/webhook/right", json=UPDATE).status_code == 503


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
