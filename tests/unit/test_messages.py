from dataclasses import replace
from datetime import date

from src.bot import messages
from src.bot.messages import CA_FOOTER, format_due_list
from src.compliance.calendar import DueItem

TODAY = date(2026, 11, 14)


def _item(**kw) -> DueItem:
    base = dict(
        obligation_id="x",
        name="GSTR-3B",
        due_date=date(2026, 11, 20),
        period_label="Oct 2026",
        confidence="verified_primary",
        note="",
        source_url="https://example.gov.in",
    )
    return DueItem(**{**base, **kw})


def test_format_line():
    out = format_due_list([_item()], TODAY)
    assert out.splitlines()[0] == "20 Nov – GSTR-3B (Oct 2026) – 6 days left"


def test_format_days_wording():
    assert "due today" in format_due_list([_item(due_date=TODAY)], TODAY)
    assert "1 day left" in format_due_list([_item(due_date=date(2026, 11, 15))], TODAY)
    assert "1 days" not in format_due_list([_item(due_date=date(2026, 11, 15))], TODAY)


def test_format_marks_unverified():
    assert "sources disagree" in format_due_list([_item(confidence="conflicting")], TODAY)
    assert "secondary source" in format_due_list([_item(confidence="secondary_only")], TODAY)
    assert "secondary" not in format_due_list([_item()], TODAY)


def test_format_footer_always_last():
    for items in ([], [_item()], [_item(), replace(_item(), name="B")]):
        out = format_due_list(items, TODAY)
        assert out.splitlines()[-1] == CA_FOOTER
        assert out.splitlines()[-2] == ""


def test_empty_list_text():
    assert format_due_list([], TODAY).startswith("Nothing due in the next 30 days.")


def test_constants():
    assert CA_FOOTER == "Confirm with your CA."
    for text in (messages.HELP_TEXT, messages.LINKED_OK_TEXT, messages.ASK_COMING_SOON_TEXT):
        assert text.endswith(CA_FOOTER)
    assert "/start" in messages.NOT_LINKED_TEXT


def test_format_alert_days_and_footer():
    out = messages.format_alert(_item(), 3)
    assert out == "Reminder: GSTR-3B (Oct 2026) is due on 20 Nov 2026 – 3 days left\n" + CA_FOOTER
    assert "due today" in messages.format_alert(_item(), 0)
    assert "1 day left" in messages.format_alert(_item(), 1)


def test_format_alert_marker_before_footer():
    out = messages.format_alert(_item(confidence="secondary_only"), 7)
    assert out.split("\n")[0].endswith(messages.MARKERS["secondary_only"])
    assert out.endswith("\n" + CA_FOOTER)
