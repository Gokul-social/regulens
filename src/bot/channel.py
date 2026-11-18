"""Outbound message channels. Plain text only (no parse_mode) so rule text is never mangled."""

from __future__ import annotations

from typing import Protocol

import httpx


class MessageChannel(Protocol):
    def send(self, chat_id: int, text: str) -> None: ...


class TelegramChannel:
    def __init__(self, token: str, client: httpx.Client | None = None) -> None:
        self._url = f"https://api.telegram.org/bot{token}/sendMessage"
        self._client = client or httpx.Client(timeout=10.0)

    def send(self, chat_id: int, text: str) -> None:
        response = self._client.post(self._url, json={"chat_id": chat_id, "text": text})
        response.raise_for_status()
