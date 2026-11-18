"""Telegram webhook. Off unless TELEGRAM_WEBHOOK_SECRET is set; the secret is the URL path."""

from __future__ import annotations

import secrets

from fastapi import APIRouter, HTTPException, Request

from src.bot.handlers import handle_update
from src.compliance.clock import today_ist

router = APIRouter()


@router.post("/telegram/webhook/{secret}")
def telegram_webhook(secret: str, update: dict, request: Request) -> dict:
    deps = request.app.state.deps
    expected = deps.settings.telegram_webhook_secret
    if not expected or not secrets.compare_digest(secret.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="Forbidden")
    if deps.channel is None:
        raise HTTPException(status_code=503, detail="Telegram channel not configured")
    handle_update(update, deps.engine, deps.channel, deps.obligations, today_ist())
    return {"ok": True}
