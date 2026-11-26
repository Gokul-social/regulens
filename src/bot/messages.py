"""All user-facing bot text lives here (plain text, English) so other languages can be added later."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import TYPE_CHECKING

from src.compliance.due_dates import DueItem
from src.receivables.service import (
    ClientSummary,
    InvoiceView,
    Totals,
    client_key,
    days_text,
    format_day,
    format_inr,
)

if TYPE_CHECKING:
    from src.ask.service import AskResult
    from src.gstcheck.rates import ServiceRate
    from src.receivables.msmed import BankRate

CA_FOOTER = "Confirm with your CA."

MARKERS = {
    "verified_primary": "",
    "secondary_only": " (secondary source, verify)",
    "conflicting": " ⚠️ (sources disagree, confirm)",
}

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

EMPTY_DUE_TEXT = "Nothing due in the next 30 days."

HELP_TEXT = (
    "I can show your compliance deadlines and answer questions about the law.\n"
    "Just type a question, for example: is ITC allowed on welding rods?\n"
    "/due - deadlines in the next 30 days\n"
    "/overdue - client bills past their due date\n"
    "/interest <client> - MSMED late-payment interest you can claim\n"
    "/gstrate - GST rates for your service types today\n"
    "/help - show this message\n"
    "\n" + CA_FOOTER
)

NOT_LINKED_TEXT = (
    "This chat isn't linked to a business yet. "
    "Send /start <code> using the code from your administrator."
)

LINKED_OK_TEXT = "Done, this chat is now linked. Send /due to see upcoming deadlines.\n\n" + CA_FOOTER

ASK_UNAVAILABLE_TEXT = (
    "I can't answer questions right now. Please try again in a little while.\n\n" + CA_FOOTER
)

ASK_LIMIT_TEXT = (
    "You have reached today's limit of questions. The limit resets tomorrow.\n\n" + CA_FOOTER
)

REDACTION_NOTE = "(I removed personal details such as GSTIN or phone numbers before searching.)"

_CHUNK_LIMIT = 4000
_MAX_SOURCES = 3


def _days_left(n: int) -> str:
    if n == 0:
        return "due today"
    if n == 1:
        return "1 day left"
    return f"{n} days left"


def format_due_list(items: list[DueItem], today: date) -> str:
    """One line per item, then a blank line and the CA footer (always the last line)."""
    lines = [
        f"{i.due_date.day:02d} {_MONTHS[i.due_date.month - 1]} – {i.name} ({i.period_label})"
        f" – {_days_left((i.due_date - today).days)}{MARKERS[i.confidence]}"
        for i in items
    ] or [EMPTY_DUE_TEXT]
    return "\n".join(lines) + "\n\n" + CA_FOOTER


def format_alert(item: DueItem, days_left: int) -> str:
    """One reminder line, then the CA footer on the next line (always the last line)."""
    due = f"{item.due_date.day:02d} {_MONTHS[item.due_date.month - 1]} {item.due_date.year}"
    return (
        f"Reminder: {item.name} ({item.period_label}) is due on {due} – "
        f"{_days_left(days_left)}{MARKERS[item.confidence]}\n" + CA_FOOTER
    )


def _split_paragraph(paragraph: str, limit: int) -> list[str]:
    return [paragraph[i : i + limit] for i in range(0, len(paragraph), limit)]


def format_answer(result: AskResult, redacted: bool) -> list[str]:
    """Answer + sources (+ redaction note) as Telegram-sized messages.

    The CA footer appears exactly once, at the end of the last message. Every
    message is at most 4000 characters (Telegram's cap is 4096).
    """
    answer = result.answer.strip()
    answer = "\n\n".join(
        p for p in (q.strip() for q in answer.replace(CA_FOOTER, "").split("\n\n")) if p
    )

    source_lines = []
    for src in result.sources[:_MAX_SOURCES]:
        eff = src.metadata.get("effective_from")
        in_force = f" (in force from {eff})" if eff else ""
        marker = MARKERS.get(src.metadata.get("confidence") or "", MARKERS["secondary_only"])
        source_lines.append(f"• {src.citation}{in_force}{marker}")

    paragraphs = [answer] if answer else []
    if source_lines:
        paragraphs.append("\n".join(["Sources:", *source_lines]))
    if redacted:
        paragraphs.append(REDACTION_NOTE)

    tail = "\n\n" + CA_FOOTER
    limit = _CHUNK_LIMIT - len(tail)
    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        for piece in _split_paragraph(para, limit):
            joined = f"{current}\n\n{piece}" if current else piece
            if len(joined) <= limit:
                current = joined
            else:
                chunks.append(current)
                current = piece
    chunks.append(current)
    chunks[-1] = chunks[-1] + tail if chunks[-1] else CA_FOOTER
    return chunks


# ---------- receivables (P3) ----------


def split_message(text: str, limit: int = _CHUNK_LIMIT) -> list[str]:
    """Split on line breaks into Telegram-sized parts (each at most `limit` chars).
    The text's own ending (the CA footer) stays at the end of the last part."""
    parts: list[str] = []
    current = ""
    for line in text.split("\n"):
        while len(line) > limit:  # a single overlong line: hard-split it
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:limit])
            line = line[limit:]
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= limit:
            current = candidate
        else:
            parts.append(current)
            current = line
    parts.append(current)
    return [p for p in parts if p.strip()] or [text]

MSMED_NOTE = (
    "Interest is under MSMED Act s.16: compound interest with monthly rests at 3 × the RBI Bank Rate. "
    "It applies if you are a Udyam-registered micro or small enterprise."
)
_MAX_LINES = 20


def _capped(lines: list[str], noun: str) -> list[str]:
    if len(lines) <= _MAX_LINES:
        return lines
    return lines[:_MAX_LINES] + [f"…and {len(lines) - _MAX_LINES} more {noun}"]


def format_overdue(clients: list[ClientSummary], totals: Totals, today: date) -> str:
    late = [c for c in clients if c.overdue > 0]
    if not late:
        return "No overdue bills right now.\n\n" + CA_FOOTER
    lines = [f"Overdue bills as of {format_day(today)}:"]
    lines += _capped(
        [
            f"• {c.client} – {format_inr(c.overdue)} overdue, up to {days_text(c.max_days_late)} late"
            f" – interest {format_inr(c.interest)}"
            for c in late
        ],
        "clients",
    )
    lines += [
        "",
        f"Total overdue: {format_inr(totals.overdue)}",
        f"Interest you can claim: {format_inr(totals.interest)}",
        "Send /interest <client name> for bill-wise detail.",
        "",
        MSMED_NOTE,
        "",
        CA_FOOTER,
    ]
    return "\n".join(lines)


def format_interest(query: str, views: list[InvoiceView], rate: "BankRate") -> str:
    """`views` are the invoices of the matched client(s); `query` is what the owner typed."""
    if not views and not query:
        return "No bills recorded yet. Ask your administrator to add them.\n\n" + CA_FOOTER
    if not views:
        return f"No bills found for “{query}”. Check the client name and try again.\n\n" + CA_FOOTER
    keys = {client_key(v.record.client) for v in views}
    who = " ".join(views[0].record.client.split()) if len(keys) == 1 else (f"“{query}”" if query else "any client")
    late = [v for v in views if v.interest > 0]
    if not late:
        return f"No interest due from {who}. Their bills are paid on time or not yet due.\n\n" + CA_FOOTER
    late.sort(key=lambda v: (v.record.client.lower(), v.due_date))
    rows = []
    for v in late:
        r = v.record
        state = (
            f"paid {format_day(r.paid_on)}, {days_text(v.days_late)} late"
            if r.paid_on
            else f"unpaid, {days_text(v.days_late)} late"
        )
        rows.append(f"• {r.client} {r.invoice_no}: {format_inr(r.amount)} – {state} – interest {format_inr(v.interest)}")
    total = sum((v.interest for v in late), Decimal(0))
    since = f", in force from {format_day(rate.effective_from)}" if rate.effective_from else ""
    source = " (secondary source, verify)" if rate.confidence != "verified_primary" else ""
    lines = [f"Late-payment interest from {who}:", *_capped(rows, "bills"), "",
             f"Total interest: {format_inr(total)}",
             f"Rate: 3 × Bank Rate {rate.rate_pct}% = {rate.rate_pct * 3}% a year, compounded monthly"
             f"{since}{source}."]
    if any(v.rate_unverified for v in late):
        lines.append("Some months fall before the current rate, where an older, unverified Bank Rate is used.")
    lines += ["", MSMED_NOTE, "", CA_FOOTER]
    return "\n".join(lines)


# ---------- GST rates (P4) ----------


def format_gst_rates(rates: dict[str, "ServiceRate"], today: date) -> str:
    lines = [f"GST rates on {format_day(today)}:"]
    for svc in rates.values():
        current = next((p for p in svc.periods if p.start <= today and (p.to is None or today <= p.to)), None)
        if current is None:
            continue
        line = f"• {svc.label} (SAC {svc.sac}): {current.rate.normalize():f}%"
        earlier = [p for p in svc.periods if p.to is not None and p.to < today]
        if earlier:
            prev = earlier[-1]
            line += f" (was {prev.rate.normalize():f}% until {format_day(prev.to)})"
        if svc.confidence == "conflicting":
            line += " ⚠️ sources disagree, confirm"
        lines.append(line)
    lines += ["", "Classification decides the rate. Use the GST check in the admin page for a full invoice check.",
              "", CA_FOOTER]
    return "\n".join(lines)
