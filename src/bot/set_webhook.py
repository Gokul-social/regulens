"""Register the Telegram webhook: `python -m src.bot.set_webhook --base-url https://<host>`.

Reads the bot token and webhook secret from Settings. Neither is ever printed:
Telegram echoes the webhook URL (which contains the secret) in getWebhookInfo,
so that field is redacted before printing.
"""

from __future__ import annotations

import argparse
import json
import sys

import httpx

from src.bot.channel import TelegramSendError, configure_logging, telegram_call
from src.config import get_settings


def register_webhook(client: httpx.Client, token: str, secret: str, base_url: str) -> dict:
    """Call setWebhook, then return a getWebhookInfo result with the URL redacted."""
    if not base_url.startswith("https://"):
        raise ValueError("--base-url must start with https:// (Telegram requires HTTPS webhooks)")
    api = f"https://api.telegram.org/bot{token}"
    webhook_url = f"{base_url.rstrip('/')}/telegram/webhook/{secret}"
    telegram_call(lambda: client.post(f"{api}/setWebhook", data={"url": webhook_url}))
    info = telegram_call(lambda: client.get(f"{api}/getWebhookInfo")).json().get("result", {})
    if info.get("url"):
        info["url"] = info["url"].replace(secret, "<secret>")
    return info


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Register the Telegram webhook.")
    parser.add_argument("--base-url", required=True, help="public HTTPS origin, e.g. https://host")
    args = parser.parse_args(argv)
    configure_logging()
    settings = get_settings()
    token, secret = settings.telegram_bot_token, settings.telegram_webhook_secret
    if not token or not secret:
        sys.exit("TELEGRAM_BOT_TOKEN and TELEGRAM_WEBHOOK_SECRET must both be set.")
    try:
        with httpx.Client(timeout=10.0) as client:
            info = register_webhook(client, token, secret, args.base_url)
    except ValueError as exc:
        sys.exit(str(exc))
    except TelegramSendError as exc:
        sys.exit(f"Telegram call failed: {exc}")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
