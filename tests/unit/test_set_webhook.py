import json

import httpx
import pytest

from src.bot.set_webhook import main, register_webhook

TOKEN = "123:SECRET-TOKEN"
SECRET = "hook-secret"


def _client(calls):
    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path.endswith("/getWebhookInfo"):
            url = f"https://example.com/telegram/webhook/{SECRET}"
            return httpx.Response(200, json={"ok": True, "result": {"url": url, "pending_update_count": 0}})
        return httpx.Response(200, json={"ok": True, "result": True})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_registers_correct_url_and_redacts_secret():
    calls = []
    info = register_webhook(_client(calls), TOKEN, SECRET, "https://example.com/")
    set_call = calls[0]
    assert set_call.url.path == f"/bot{TOKEN}/setWebhook"
    assert f"url=https%3A%2F%2Fexample.com%2Ftelegram%2Fwebhook%2F{SECRET}" in set_call.content.decode()
    assert calls[1].url.path.endswith("/getWebhookInfo")
    assert SECRET not in json.dumps(info)
    assert info["pending_update_count"] == 0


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
