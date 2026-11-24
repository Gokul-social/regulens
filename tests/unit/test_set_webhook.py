import json

import httpx
import pytest

from src.bot.set_webhook import main, register_webhook

TOKEN = "123:SECRET-TOKEN"
SECRET = "hook-secret_1"


def _client(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path.endswith("/getWebhookInfo"):
            url = "https://example.com/telegram/webhook"
            return httpx.Response(200, json={"ok": True, "result": {"url": url, "pending_update_count": 0}})
        return httpx.Response(200, json={"ok": True, "result": True})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_registers_fixed_url_with_secret_token():
    calls = []
    info = register_webhook(_client(calls), TOKEN, SECRET, "https://example.com/")
    set_call = calls[0]
    assert set_call.url.path == f"/bot{TOKEN}/setWebhook"
    body = set_call.content.decode()
    assert "url=https%3A%2F%2Fexample.com%2Ftelegram%2Fwebhook&" in body + "&"
    assert SECRET not in body.split("secret_token")[0]
    assert f"secret_token={SECRET}" in body
    assert calls[1].url.path.endswith("/getWebhookInfo")
    assert SECRET not in json.dumps(info)
    assert info["pending_update_count"] == 0


@pytest.mark.parametrize("bad", ["has space", "semi;colon", "x" * 257, "", "dot.dot"])
def test_rejects_invalid_secret_token(bad):
    calls = []
    with pytest.raises(ValueError, match="secret_token"):
        register_webhook(_client(calls), TOKEN, bad, "https://example.com")
    assert calls == []


def test_main_exits_1_with_message_on_invalid_secret(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "bad secret!")
    with pytest.raises(SystemExit) as exc:
        main(["--base-url", "https://example.com"])
    assert "secret_token" in str(exc.value)
    assert "bad secret" not in str(exc.value)


def test_rejects_http_base_url():
    calls = []
    with pytest.raises(ValueError):
        register_webhook(_client(calls), TOKEN, SECRET, "http://example.com")
    assert calls == []


def test_main_exits_without_token_or_secret(monkeypatch):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", "")
    with pytest.raises(SystemExit) as exc:
        main(["--base-url", "https://example.com"])
    assert "must both be set" in str(exc.value)


def test_main_output_has_no_token_or_secret(monkeypatch, capsys):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_WEBHOOK_SECRET", SECRET)
    real = httpx.Client
    transport = _client([])._transport
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=transport))
    main(["--base-url", "https://example.com"])
    out = capsys.readouterr()
    assert TOKEN not in out.out + out.err
    assert SECRET not in out.out + out.err
