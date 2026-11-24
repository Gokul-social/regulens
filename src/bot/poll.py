"""Local-dev long-polling loop: `python -m src.bot.poll`. Production uses the webhook."""

from __future__ import annotations

import logging
import sys
import time
from typing import Callable

import httpx

from src.api.main import _build_real_dependencies
from src.bot.channel import TelegramChannel, configure_logging, TelegramSendError, telegram_call
from src.ask.service import make_ask
from src.bot.handlers import handle_update
from src.compliance.clock import today_ist
from src.config import get_settings

log = logging.getLogger("bot.poll")


def poll_once(
    client: httpx.Client, token: str, offset: int | None, handle: Callable[[dict], None]
) -> int | None:
    """Fetch one batch of updates, pass each to `handle`, return the next offset."""
    params: dict[str, int] = {"timeout": 30}
    if offset is not None:
        params["offset"] = offset
    response = telegram_call(
        lambda: client.get(f"https://api.telegram.org/bot{token}/getUpdates", params=params)
    )
    for update in response.json().get("result", []):
        try:
            handle(update)
        except Exception:
            log.exception("failed to handle update %s", update.get("update_id"))
        offset = update["update_id"] + 1
    return offset


def backoff_seconds(failures: int) -> float:
    """2 s after the first failure, doubling, capped at 30 s."""
    return min(2.0 * 2 ** min(failures - 1, 4), 30.0)


def build_update_handler(deps, channel) -> Callable[[dict], None]:
    """Per-update handler wired to the real Ask backend (same wiring as the webhook)."""
    ask = make_ask(deps.engine, deps.embeddings, deps.reranker, deps.llm, deps.settings)

    def handle(update: dict) -> None:
        handle_update(
            update,
            deps.engine,
            channel,
            deps.obligations,
            today_ist(),
            ask=ask,
            ask_daily_limit=deps.settings.ask_daily_limit,
        )

    return handle


def main() -> None:
    configure_logging()
    settings = get_settings()
    token = settings.telegram_bot_token
    if not token:
        sys.exit("TELEGRAM_BOT_TOKEN is not set. Put it in .env and try again.")
    channel = TelegramChannel(token)
    handle = build_update_handler(_build_real_dependencies(), channel)

    offset: int | None = None
    failures = 0
    with httpx.Client(timeout=40.0) as client:
        while True:
            try:
                offset = poll_once(client, token, offset, handle)
                failures = 0
            except TelegramSendError as exc:
                failures += 1
                log.error("getUpdates failed (%s); retrying", exc)
                time.sleep(backoff_seconds(failures))


if __name__ == "__main__":
    main()
