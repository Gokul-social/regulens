"""Register the Telegram webhook: `python -m src.bot.set_webhook --base-url https://<host>`.

Reads the bot token and webhook secret from Settings. Neither is ever printed.
The secret is sent to Telegram as `secret_token`; Telegram then echoes it back
in the X-Telegram-Bot-Api-Secret-Token header on every update.
"""

from __future__ import annotations

import argparse
import json
import re
import sys

import httpx

from src.bot.channel import TelegramSendError, configure_logging, telegram_call
from src.config import get_settings


SECRET_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{1,256}")


def register_webhook(client: httpx.Client, token: str, secret: str, base_url: str) -> dict:
    """Call setWebhook with a secret_token, then return the getWebhookInfo result."""
    if not SECRET_TOKEN_RE.fullmatch(secret):
        raise ValueError(
            "TELEGRAM_WEBHOOK_SECRET must be 1-256 characters from A-Z a-z 0-9 _ - (Telegram's secret_token rule)"
        )
    if not base_url.startswith("https://"):
        raise ValueError("--base-url must start with https:// (Telegram requires HTTPS webhooks)")
    api = f"https://api.telegram.org/bot{token}"
    webhook_url = f"{base_url.rstrip('/')}/telegram/webhook"
    telegram_call(
        lambda: client.post(f"{api}/setWebhook", data={"url": webhook_url, "secret_token": secret})
    )
    info = telegram_call(lambda: client.get(f"{api}/getWebhookInfo")).json().get("result", {})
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
