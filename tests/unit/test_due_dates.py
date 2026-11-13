from datetime import date

import pytest
from pydantic import ValidationError

from src.compliance.due_dates import DueItem, due_dates
from src.compliance.obligations import (
    AnnualDate,
    MonthlySchedule,
    Obligation,
    load_obligations,
)


def _ob(oid: str) -> Obligation:
    return next(ob for ob in load_obligations() if ob.id == oid)


def _dates(items: list[DueItem]) -> list[date]:
    return [i.due_date for i in items]


def test_gstr3b_monthly_nov_2026():
    items = due_dates(_ob("gstr3b_monthly"), date(2026, 11, 1), date(2026, 11, 30))
    assert len(items) == 1
    assert items[0].due_date == date(2026, 11, 20)
    assert items[0].period_label == "Oct 2026"
    assert items[0].obligation_id == "gstr3b_monthly"


def test_tds_march_override():
    items = due_dates(_ob("tds_deposit"), date(2027, 4, 1), date(2027, 4, 30))
    assert [(i.due_date, i.period_label) for i in items] == [(date(2027, 4, 30), "Mar 2027")]


def test_tds_regular_month_uses_day():
    items = due_dates(_ob("tds_deposit"), date(2026, 11, 1), date(2026, 11, 30))
    assert [(i.due_date, i.period_label) for i in items] == [(date(2026, 11, 7), "Oct 2026")]


def test_quarterly_qrmp_due_months():
    items = due_dates(_ob("gstr3b_qrmp_tn"), date(2026, 5, 1), date(2027, 4, 30))
    assert _dates(items) == [
        date(2026, 7, 22),
        date(2026, 10, 22),
        date(2027, 1, 22),
        date(2027, 4, 22),
    ]
    assert [i.period_label for i in items] == [
        "Q1 FY2026-27",
        "Q2 FY2026-27",
        "Q3 FY2026-27",
        "Q4 FY2026-27",
    ]


def test_pmt06_skips_quarter_end_months():
    items = due_dates(_ob("pmt06_qrmp"), date(2026, 7, 1), date(2026, 7, 31))
    assert items == []
    items = due_dates(_ob("pmt06_qrmp"), date(2026, 6, 1), date(2026, 6, 30))
    assert [(i.due_date, i.period_label) for i in items] == [(date(2026, 6, 25), "May 2026")]


def test_month_end_clamp():
    ob = _ob("gstr3b_monthly").model_copy(update={"schedule": MonthlySchedule(kind="monthly", day=31)})
    feb = due_dates(ob, date(2027, 2, 1), date(2027, 2, 28))
    assert _dates(feb) == [date(2027, 2, 28)]
    nov = due_dates(ob, date(2026, 11, 1), date(2026, 11, 30))
    assert _dates(nov) == [date(2026, 11, 30)]


def test_override_earlier_month_rolls_year():
    sched = MonthlySchedule(kind="monthly", day=7, overrides={"12": "01-15"})
    ob = _ob("tds_deposit").model_copy(update={"schedule": sched})
    items = due_dates(ob, date(2027, 1, 1), date(2027, 1, 31))
    assert [(i.due_date, i.period_label) for i in items] == [(date(2027, 1, 15), "Dec 2026")]


def test_advance_tax_fy_labels():
    items = due_dates(_ob("advance_tax"), date(2026, 4, 1), date(2027, 3, 31))
    by_date = {i.due_date: i.period_label for i in items}
    assert by_date[date(2026, 12, 15)] == "Instalment 3 FY2026-27"
    assert by_date[date(2027, 3, 15)] == "Instalment 4 FY2026-27"
    assert len(items) == 4


def test_gstr9_label():
    items = due_dates(_ob("gstr9_annual"), date(2026, 12, 31), date(2026, 12, 31))
    assert [(i.due_date, i.period_label) for i in items] == [(date(2026, 12, 31), "FY2025-26")]


def test_tds_q4_label_previous_fy():
    ob = _ob("tds_return_140")
    q4 = due_dates(ob, date(2027, 5, 31), date(2027, 5, 31))
    assert [i.period_label for i in q4] == ["Q4 FY2026-27"]
    q1 = due_dates(ob, date(2026, 7, 31), date(2026, 7, 31))
    assert [i.period_label for i in q1] == ["Q1 FY2026-27"]


def test_extension_replaces_due_date():
    ob = _ob("gstr9_annual").model_copy(update={"extensions": {"FY2025-26": date(2027, 1, 31)}})
    items = due_dates(ob, date(2026, 12, 1), date(2027, 2, 28))
    assert [(i.due_date, i.period_label) for i in items] == [(date(2027, 1, 31), "FY2025-26")]
    assert due_dates(ob, date(2026, 12, 1), date(2026, 12, 31)) == []


def test_effective_from_respected():
    items = due_dates(_ob("tds_return_140"), date(2025, 1, 1), date(2026, 12, 31))
    assert items
    assert all(i.due_date >= date(2026, 4, 1) for i in items)


def test_effective_to_respected():
    ob = _ob("gstr3b_monthly").model_copy(update={"effective_to": date(2026, 11, 19)})
    assert due_dates(ob, date(2026, 11, 1), date(2026, 11, 30)) == []


def test_range_inclusive_and_sorted_no_dupes():
    ob = _ob("gstr3b_monthly")
    items = due_dates(ob, date(2026, 11, 20), date(2026, 12, 20))
    assert _dates(items) == [date(2026, 11, 20), date(2026, 12, 20)]
    long = due_dates(ob, date(2026, 1, 1), date(2028, 12, 31))
    assert _dates(long) == sorted(set(_dates(long)))


def test_leap_day_clamped():
    ob = _ob("gstr9_annual").model_copy(
        update={
            "schedule": _ob("gstr9_annual").schedule.model_copy(update={"dates": [AnnualDate(md="02-29")]})
        }
    )
    items = due_dates(ob, date(2027, 2, 1), date(2027, 2, 28))
    assert _dates(items) == [date(2027, 2, 28)]


def test_start_after_end_is_empty():
    assert due_dates(_ob("gstr3b_monthly"), date(2026, 12, 1), date(2026, 11, 1)) == []


def test_due_item_carries_metadata_and_is_frozen():
    ob = _ob("gstr3b_monthly")
    item = due_dates(ob, date(2026, 11, 1), date(2026, 11, 30))[0]
    assert (item.name, item.confidence, item.note, item.source_url) == (
        ob.name,
        ob.confidence,
        ob.note,
        ob.source_url,
    )
    with pytest.raises(AttributeError):
        item.due_date = date(2026, 1, 1)  # type: ignore[misc]


def _row(**sched_over):
    ob = _ob("tds_deposit").model_dump(mode="json")
    ob["schedule"] = {"kind": "monthly", "day": 7, **sched_over}
    return ob


def test_invalid_annual_md_rejected():
    ob = _ob("advance_tax").model_dump(mode="json")
    ob["schedule"]["dates"] = [{"md": "13-45"}]
    with pytest.raises(ValidationError):
        Obligation.model_validate(ob)


def test_invalid_override_value_and_key_rejected():
    with pytest.raises(ValidationError):
        Obligation.model_validate(_row(overrides={"3": "02-30"}))
    with pytest.raises(ValidationError):
        Obligation.model_validate(_row(overrides={"0": "04-30"}))
    with pytest.raises(ValidationError):
        Obligation.model_validate(_row(overrides={"13": "04-30"}))
    Obligation.model_validate(_row(overrides={"3": "04-30"}))
    Obligation.model_validate(_row(overrides={"2": "02-29"}))


def test_quarterly_includes_prior_fy_q4_due_in_april():
    items = due_dates(_ob("gstr3b_qrmp_tn"), date(2026, 4, 1), date(2026, 4, 30))
    assert [(i.due_date, i.period_label) for i in items] == [(date(2026, 4, 22), "Q4 FY2025-26")]


def test_annual_extension_crossing_year_is_found():
    ob = _ob("gstr9_annual").model_copy(update={"extensions": {"FY2025-26": date(2027, 1, 31)}})
    items = due_dates(ob, date(2027, 1, 1), date(2027, 1, 31))
    assert [(i.due_date, i.period_label) for i in items] == [(date(2027, 1, 31), "FY2025-26")]


def test_extension_moves_only_one_installment():
    ob = _ob("tds_return_140").model_copy(update={"extensions": {"Q4 FY2026-27": date(2027, 6, 30)}})
    items = due_dates(ob, date(2026, 6, 1), date(2027, 6, 30))
    assert [(i.due_date, i.period_label) for i in items] == [
        (date(2026, 7, 31), "Q1 FY2026-27"),
        (date(2026, 10, 31), "Q2 FY2026-27"),
        (date(2027, 1, 31), "Q3 FY2026-27"),
        (date(2027, 6, 30), "Q4 FY2026-27"),
    ]


def test_multi_date_schedule_needs_unique_labels():
    ob = _ob("advance_tax").model_dump(mode="json")
    ob["schedule"]["dates"][1]["label"] = None
    with pytest.raises(ValidationError):
        Obligation.model_validate(ob)
    ob["schedule"]["dates"][1]["label"] = ob["schedule"]["dates"][0]["label"]
    with pytest.raises(ValidationError):
        Obligation.model_validate(ob)


def test_invalid_day_and_period_months_rejected():
    with pytest.raises(ValidationError):
        Obligation.model_validate(_row(day=32))
    with pytest.raises(ValidationError):
        Obligation.model_validate(_row(day=0))
    with pytest.raises(ValidationError):
        Obligation.model_validate(_row(period_months=[13]))
