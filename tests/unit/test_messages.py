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
    for text in (messages.HELP_TEXT, messages.LINKED_OK_TEXT, messages.ASK_UNAVAILABLE_TEXT, messages.ASK_LIMIT_TEXT):
        assert text.endswith(CA_FOOTER)
    assert "/start" in messages.NOT_LINKED_TEXT
    assert "question" in messages.HELP_TEXT
    assert "tomorrow" in messages.ASK_LIMIT_TEXT
    assert not hasattr(messages, "ASK_COMING_SOON_TEXT")


def test_format_alert_days_and_footer():
    out = messages.format_alert(_item(), 3)
    assert out == "Reminder: GSTR-3B (Oct 2026) is due on 20 Nov 2026 – 3 days left\n" + CA_FOOTER
    assert "due today" in messages.format_alert(_item(), 0)
    assert "1 day left" in messages.format_alert(_item(), 1)


def test_format_alert_marker_before_footer():
    out = messages.format_alert(_item(confidence="secondary_only"), 7)
    assert out.split("\n")[0].endswith(messages.MARKERS["secondary_only"])
    assert out.endswith("\n" + CA_FOOTER)


def _ask_result(answer, sources=()):
    from src.ask.service import AskResult

    return AskResult(answer=answer, sources=list(sources))


def _ranked(citation, **meta):
    from src.common.models import RankedResult

    return RankedResult(id=citation, content="x", metadata=meta, relevance_score=1.0, citation=citation)


def test_format_answer_splits_long_text():
    answer = "\n\n".join(["word " * 200] * 9) + "\n\n" + CA_FOOTER  # ~9,000 chars
    chunks = messages.format_answer(_ask_result(answer), redacted=False)
    assert len(chunks) >= 3
    assert all(len(c) <= 4000 for c in chunks)
    assert sum(c.count(CA_FOOTER) for c in chunks) == 1
    assert chunks[-1].endswith(CA_FOOTER)


def test_format_answer_hard_splits_one_huge_paragraph():
    chunks = messages.format_answer(_ask_result("a" * 9000), redacted=False)
    assert all(len(c) <= 4000 for c in chunks) and len(chunks) >= 3
    assert sum(c.count(CA_FOOTER) for c in chunks) == 1


def test_format_answer_shows_unverified_marker_and_sources():
    srcs = [
        _ranked("CGST s.16", effective_from="2017-07-01", confidence="secondary_only"),
        _ranked("Rule 36", confidence="verified_primary"),
        _ranked("A"), _ranked("B"),
    ]
    (chunk,) = messages.format_answer(_ask_result("ITC is allowed.\n\n" + CA_FOOTER, srcs), redacted=True)
    assert "• CGST s.16 (in force from 2017-07-01)" + messages.MARKERS["secondary_only"] in chunk
    assert "• Rule 36\n" in chunk
    assert "• B" not in chunk  # at most 3 sources
    assert messages.REDACTION_NOTE in chunk
    assert chunk.count(CA_FOOTER) == 1 and chunk.endswith(CA_FOOTER)


def test_format_answer_no_redaction_note_when_not_redacted():
    (chunk,) = messages.format_answer(_ask_result("Yes."), redacted=False)
    assert messages.REDACTION_NOTE not in chunk


def test_format_answer_missing_confidence_shows_unverified_marker():
    (chunk,) = messages.format_answer(_ask_result("Yes.", [_ranked("Rule X")]), redacted=False)
    assert "• Rule X" + messages.MARKERS["secondary_only"] in chunk


def test_format_answer_strips_footer_everywhere_in_answer():
    answer = f"First part. {CA_FOOTER}\n\nSecond part.\n\n{CA_FOOTER}"
    chunks = messages.format_answer(_ask_result(answer), redacted=False)
    assert sum(c.count(CA_FOOTER) for c in chunks) == 1
    assert chunks[-1].endswith(CA_FOOTER)


def test_format_answer_empty_answer_has_no_leading_blank_lines():
    assert messages.format_answer(_ask_result(""), redacted=False) == [CA_FOOTER]
