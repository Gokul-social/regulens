"""Telegram webhook. Off unless TELEGRAM_WEBHOOK_SECRET is set; the secret arrives in a header, never the URL (URLs end up in access logs)."""

from __future__ import annotations

import logging
import secrets

from fastapi import APIRouter, Header, HTTPException, Request

from src.bot.channel import TelegramSendError
from src.bot.handlers import handle_update
from src.compliance.clock import today_ist

router = APIRouter()
log = logging.getLogger("bot.webhook")


@router.post("/telegram/webhook")
def telegram_webhook(
    update: dict,
    request: Request,
    secret: str | None = Header(default=None, alias="X-Telegram-Bot-Api-Secret-Token"),
) -> dict:
    deps = request.app.state.deps
    expected = deps.settings.telegram_webhook_secret
    if not expected or not secret or not secrets.compare_digest(secret.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="Forbidden")
    if deps.channel is None:
        raise HTTPException(status_code=503, detail="Telegram channel not configured")
    try:
        handle_update(update, deps.engine, deps.channel, deps.obligations, today_ist())
    except TelegramSendError as exc:
        # Still 200: a non-2xx makes Telegram redeliver the update forever (e.g. user blocked the bot).
        log.error("reply failed for update %s (%s)", update.get("update_id"), exc)
    return {"ok": True}
