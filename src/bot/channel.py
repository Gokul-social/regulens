"""Outbound message channels. Plain text only (no parse_mode) so rule text is never mangled."""

from __future__ import annotations

import logging
from typing import Callable, Protocol

import httpx


def configure_logging() -> None:
    """basicConfig at INFO, but keep httpx/httpcore quiet: their INFO lines include the bot-token URL."""
    logging.basicConfig(level=logging.INFO)
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.WARNING)


class TelegramSendError(Exception):
    """A Telegram call failed. Carries only a status code or short reason, never the URL or token."""


def telegram_call(do: Callable[[], httpx.Response]) -> httpx.Response:
    """Run an HTTP call to Telegram, converting any failure into a token-free TelegramSendError."""
    try:
        response = do()
    except httpx.HTTPError as exc:
        raise TelegramSendError(f"transport error: {type(exc).__name__}") from None
    if not response.is_success:
        raise TelegramSendError(f"HTTP {response.status_code}")
    return response


class MessageChannel(Protocol):
    def send(self, chat_id: int, text: str) -> None: ...


class TelegramChannel:
    def __init__(self, token: str, client: httpx.Client | None = None) -> None:
        self._url = f"https://api.telegram.org/bot{token}/sendMessage"
        self._client = client or httpx.Client(timeout=10.0)

    def send(self, chat_id: int, text: str) -> None:
        telegram_call(lambda: self._client.post(self._url, json={"chat_id": chat_id, "text": text}))
