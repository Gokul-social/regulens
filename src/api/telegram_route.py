"""Telegram webhook. Off unless TELEGRAM_WEBHOOK_SECRET is set; the secret arrives in a header, never the URL (URLs end up in access logs)."""

from __future__ import annotations

import logging
import secrets

from fastapi import APIRouter, BackgroundTasks, Header, HTTPException, Request

from src.ask.service import answer_question
from src.bot.channel import TelegramSendError
from src.bot.handlers import handle_update
from src.compliance.clock import today_ist

router = APIRouter()
log = logging.getLogger("bot.webhook")


def _process(update: dict, deps) -> None:
    """Runs after the 200 is sent. Logs the update id and exception type only, never message text."""
    try:
        handle_update(
            update,
            deps.engine,
            deps.channel,
            deps.obligations,
            today_ist(),
            ask=lambda q: answer_question(
                deps.engine, deps.embeddings, deps.reranker, deps.llm, deps.settings, q, as_of=today_ist()
            ),
            ask_daily_limit=deps.settings.ask_daily_limit,
        )
    except TelegramSendError as exc:
        log.error("reply failed for update %s (%s)", update.get("update_id"), exc)
    except Exception as exc:
        log.error("update %s failed (%s)", update.get("update_id"), type(exc).__name__)


@router.post("/telegram/webhook")
def telegram_webhook(
    update: dict,
    request: Request,
    background_tasks: BackgroundTasks,
    secret: str | None = Header(default=None, alias="X-Telegram-Bot-Api-Secret-Token"),
) -> dict:
    deps = request.app.state.deps
    expected = deps.settings.telegram_webhook_secret
    if not expected or not secret or not secrets.compare_digest(secret.encode(), expected.encode()):
        raise HTTPException(status_code=403, detail="Forbidden")
    if deps.channel is None:
        raise HTTPException(status_code=503, detail="Telegram channel not configured")
    # Always 200 quickly: answering can take seconds, and a non-2xx makes Telegram redeliver forever.
    background_tasks.add_task(_process, update, deps)
    return {"ok": True}
