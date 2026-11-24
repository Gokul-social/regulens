"""Daily deadline alerts: `python -m src.compliance.alerts`. Idempotent via the alerts_sent ledger."""

from __future__ import annotations

import logging
import sys
from collections import defaultdict
from datetime import date

from sqlalchemy import Engine, create_engine, text

from src.bot.channel import MessageChannel, TelegramChannel, TelegramSendError, configure_logging
from src.bot.messages import format_alert
from src.business.repo import get_business, list_linked_users
from src.compliance.calendar import upcoming
from src.compliance.clock import today_ist
from src.compliance.obligations import Obligation, load_obligations
from src.config import get_settings

log = logging.getLogger("compliance.alerts")

ALERT_BUCKETS = (7, 3, 1, 0)


def alert_bucket(days_left: int) -> int | None:
    """Tightest alert bucket covering `days_left`; None when outside the 0..7 day window."""
    if days_left < 0 or days_left > max(ALERT_BUCKETS):
        return None
    return min(b for b in ALERT_BUCKETS if b >= days_left)


def _already_sent(engine: Engine, business_id: int, obligation_id: str, due: date, bucket: int) -> bool:
    with engine.connect() as conn:
        return (
            conn.execute(
                text(
                    "SELECT 1 FROM alerts_sent WHERE business_id = :b AND obligation_id = :o "
                    "AND due_date = :d AND bucket <= :k LIMIT 1"
                ),
                {"b": business_id, "o": obligation_id, "d": due, "k": bucket},
            ).first()
            is not None
        )


def _record(engine: Engine, business_id: int, obligation_id: str, due: date, bucket: int) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                "INSERT INTO alerts_sent (business_id, obligation_id, due_date, bucket) "
                "VALUES (:b, :o, :d, :k) ON CONFLICT DO NOTHING"
            ),
            {"b": business_id, "o": obligation_id, "d": due, "k": bucket},
        )


def send_due_alerts(
    engine: Engine, channel: MessageChannel, obligations: list[Obligation], today: date
) -> int:
    """Send each not-yet-alerted deadline in the next 7 days to every linked user of its business.

    Returns the number of messages sent.
    """
    users_by_business = defaultdict(list)
    for user in list_linked_users(engine):
        users_by_business[user.business_id].append(user)

    sent = 0
    for business_id, users in users_by_business.items():
        profile = get_business(engine, business_id)
        if profile is None:
            continue
        for item in upcoming(profile, obligations, today, days=7):
            days_left = (item.due_date - today).days
            bucket = alert_bucket(days_left)
            if bucket is None:
                continue
            if _already_sent(engine, business_id, item.obligation_id, item.due_date, bucket):
                continue
            text_out = format_alert(item, days_left)
            delivered = 0
            for user in users:
                try:
                    channel.send(user.telegram_chat_id, text_out)
                except TelegramSendError as exc:
                    log.error("alert for user %s failed (%s)", user.id, exc)
                    continue
                delivered += 1
            if delivered:
                _record(engine, business_id, item.obligation_id, item.due_date, bucket)
            sent += delivered
    return sent


def main() -> None:
    configure_logging()
    settings = get_settings()
    if not settings.telegram_bot_token:
        print("TELEGRAM_BOT_TOKEN is not set. Put it in .env and try again.", file=sys.stderr)
        sys.exit(1)
    engine = create_engine(settings.database_url)
    count = send_due_alerts(
        engine, TelegramChannel(settings.telegram_bot_token), load_obligations(), today_ist()
    )
    log.info("sent %d alert message(s)", count)


if __name__ == "__main__":
    main()
