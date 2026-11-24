"""All user-facing bot text lives here (plain text, English) so other languages can be added later."""

from __future__ import annotations

from datetime import date

from src.compliance.due_dates import DueItem

CA_FOOTER = "Confirm with your CA."

MARKERS = {
    "verified_primary": "",
    "secondary_only": " (secondary source, verify)",
    "conflicting": " ⚠️ (sources disagree, confirm)",
}

_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

EMPTY_DUE_TEXT = "Nothing due in the next 30 days."

HELP_TEXT = (
    "I can show your compliance deadlines.\n"
    "/due - deadlines in the next 30 days\n"
    "/help - show this message\n"
    "\n" + CA_FOOTER
)

NOT_LINKED_TEXT = (
    "This chat isn't linked to a business yet. "
    "Send /start <code> using the code from your administrator."
)

LINKED_OK_TEXT = "Done, this chat is now linked. Send /due to see upcoming deadlines.\n\n" + CA_FOOTER

ASK_COMING_SOON_TEXT = (
    "Free-text questions about rules are coming soon. For now, send /due to see upcoming deadlines.\n\n"
    + CA_FOOTER
)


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
