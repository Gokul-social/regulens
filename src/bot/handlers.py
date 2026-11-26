"""Telegram update handling. Business data is only ever sent to a linked chat."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime, timezone

from sqlalchemy import Engine

from src.ask.scrub import scrub
from src.ask.service import AskResult, AskUnavailable
from src.bot.channel import MessageChannel
from src.bot.messages import (
    ASK_LIMIT_TEXT,
    ASK_UNAVAILABLE_TEXT,
    HELP_TEXT,
    LINKED_OK_TEXT,
    NOT_LINKED_TEXT,
    format_answer,
    format_due_list,
    format_gst_rates,
    format_interest,
    format_overdue,
    split_message,
)
from src.business.repo import (
    count_asks_today,
    find_user_by_chat,
    get_business,
    link_telegram,
    list_user_names,
    record_ask,
)
from src.compliance.calendar import upcoming
from src.compliance.obligations import Obligation
from src.gstcheck.rates import default_service_rates
from src.receivables.msmed import bank_rate_on
from src.receivables.repo import list_invoices
from src.receivables.service import client_key, default_bank_rates, summarise, view_invoice


def handle_update(
    update: dict,
    engine: Engine,
    channel: MessageChannel,
    obligations: list[Obligation],
    today: date,
    ask: Callable[[str], AskResult] | None = None,
    ask_daily_limit: int = 20,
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
        return
    if command == "/gstrate":
        channel.send(chat_id, format_gst_rates(default_service_rates(), today))
        return
    if command in ("/overdue", "/interest"):
        # Owner money data: deterministic commands only, never sent to the LLM.
        rates = default_bank_rates()
        views = [view_invoice(r, today, rates) for r in list_invoices(engine, user.business_id)]
        if command == "/overdue":
            reply = format_overdue(*summarise(views), today)
        else:
            query = " ".join(parts[1:]).strip()
            if query:
                views = [v for v in views if client_key(query) in client_key(v.record.client)]
            reply = format_interest(query, views, bank_rate_on(list(rates), today))
        for chunk in split_message(reply):
            channel.send(chat_id, chunk)
        return

    # Free text is a law question. Only the scrubbed text may go past this point.
    names = [profile.name, *list_user_names(engine, user.business_id)]
    scrubbed = scrub(text.strip(), known_names=names)
    if count_asks_today(engine, user.id, today) >= ask_daily_limit:
        channel.send(chat_id, ASK_LIMIT_TEXT)
        return
    if ask is None:
        channel.send(chat_id, ASK_UNAVAILABLE_TEXT)
        return
    try:
        result = ask(scrubbed.text)
    except AskUnavailable:
        channel.send(chat_id, ASK_UNAVAILABLE_TEXT)
        return
    record_ask(engine, user.business_id, user.id, today, len(scrubbed.redactions))
    for chunk in format_answer(result, bool(scrubbed.redactions)):
        channel.send(chat_id, chunk)
