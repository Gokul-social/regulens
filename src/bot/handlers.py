"""Telegram update handling. Business data is only ever sent to a linked chat."""

from __future__ import annotations

from datetime import date, datetime, timezone

from sqlalchemy import Engine

from src.bot.channel import MessageChannel
from src.bot.messages import (
    ASK_COMING_SOON_TEXT,
    HELP_TEXT,
    LINKED_OK_TEXT,
    NOT_LINKED_TEXT,
    format_due_list,
)
from src.business.repo import find_user_by_chat, get_business, link_telegram
from src.compliance.calendar import upcoming
from src.compliance.obligations import Obligation


def handle_update(
    update: dict, engine: Engine, channel: MessageChannel, obligations: list[Obligation], today: date
) -> None:
    message = update.get("message") or {}
    chat_id = (message.get("chat") or {}).get("id")
    text = message.get("text")
    if chat_id is None or not isinstance(text, str):
        return
    parts = text.strip().split()
    if not parts:
        return
    command = parts[0].split("@", 1)[0]

    if command == "/help":
        channel.send(chat_id, HELP_TEXT)
        return
    if command == "/start":
        if find_user_by_chat(engine, chat_id) is not None:
            channel.send(chat_id, LINKED_OK_TEXT)  # already linked
            return
        if len(parts) < 2:
            channel.send(chat_id, NOT_LINKED_TEXT)
            return
        user = link_telegram(engine, parts[1].strip().upper(), chat_id, datetime.now(timezone.utc))
        channel.send(chat_id, LINKED_OK_TEXT if user else NOT_LINKED_TEXT)
        return

    user = find_user_by_chat(engine, chat_id)
    profile = get_business(engine, user.business_id) if user else None
    if profile is None:
        channel.send(chat_id, NOT_LINKED_TEXT)
        return
    if command == "/due":
        channel.send(chat_id, format_due_list(upcoming(profile, obligations, today), today))
    else:
        channel.send(chat_id, ASK_COMING_SOON_TEXT)
