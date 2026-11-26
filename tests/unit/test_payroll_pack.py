"""P5 monthly compliance pack: wage sheet, EPF/ESI, ECR text, wage register,
muster-roll check. Parameters come from research notes (labour_safety.md)."""

from datetime import date
from decimal import Decimal

import pytest

from src.payroll.pack import (
    PackError,
    WorkerRow,
    build_pack,
    load_labour_params,
    parse_muster_csv,
    parse_wage_csv,
)

P = load_labour_params()


def w(name="Ravi Kumar", uan="100000000001", ip="1000000001", days=26, daily="800", allowances="0", ot="0"):
    return WorkerRow(name=name, uan=uan, esic_ip=ip, paid_days=days, daily_wage=Decimal(daily),
                     allowances=Decimal(allowances), ot_hours=Decimal(ot))


def test_epf_on_new_ceiling():
    pack = build_pack([w()], 2026, 10, "TN", P)
    r = pack.rows[0]
    assert r.basic_da == Decimal("20800.00") and r.gross == Decimal("20800.00")
    assert r.epf_wages == 20800 and r.eps_wages == 20800
    assert (r.epf_employee, r.eps_employer, r.epf_employer_diff) == (2496, 1733, 763)
    assert r.ncp_days == 5  # 31 days in October, 26 paid


def test_epf_on_old_ceiling():
    r = build_pack([w()], 2026, 8, "TN", P).rows[0]
    assert r.epf_wages == 15000
    assert (r.epf_employee, r.eps_employer, r.epf_employer_diff) == (1800, 1250, 550)


def test_esi_applies_up_to_21000_gross():
    r = build_pack([w()], 2026, 10, "TN", P).rows[0]
    assert (r.esi_employee, r.esi_employer) == (Decimal("156.00"), Decimal("676.00"))
    high = build_pack([w(daily="830")], 2026, 10, "TN", P).rows[0]  # 21,580 gross
    assert (high.esi_employee, high.esi_employer) == (Decimal("0.00"), Decimal("0.00"))


def test_overtime_at_double_rate_and_fifty_percent_rule():
    r = build_pack([w(daily="300", allowances="12000", ot="0")], 2026, 10, "TN", P).rows[0]
    assert r.gross == Decimal("19800.00")
    assert r.pf_base == Decimal("9900.00")  # 7,800 + (12,000 - 50% of 19,800)
    ot = build_pack([w(ot="10")], 2026, 10, "TN", P).rows[0]
    assert ot.ot_pay == Decimal("2000.00")  # 10 h x (800 / 8) x 2


def test_net_pay_and_employer_cost():
    r = build_pack([w()], 2026, 10, "TN", P).rows[0]
    assert r.net_pay == Decimal("20800.00") - 2496 - Decimal("156.00")
    assert r.employer_cost == Decimal("20800.00") + 1733 + 763 + Decimal("676.00")


def test_minimum_wage_check_tn_only():
    pack = build_pack([w(name="Low Pay", daily="380")], 2026, 10, "TN", P)
    assert any("Low Pay" in x and "402.08" in x for x in pack.warnings)
    pack = build_pack([w(daily="380")], 2026, 10, "KA", P)
    assert not any("402.08" in x for x in pack.warnings)
    assert any("minimum wage" in x.lower() and "not loaded" in x for x in pack.warnings)


def test_september_2026_split_month_refused():
    with pytest.raises(PackError, match="split"):
        build_pack([w()], 2026, 9, "TN", P)


def test_invalid_rows():
    with pytest.raises(PackError, match="paid days"):
        build_pack([w(days=31)], 2026, 11, "TN", P)  # November has 30 days
    with pytest.raises(PackError, match="UAN"):
        build_pack([w(name="A"), w(name="B")], 2026, 10, "TN", P)  # same UAN twice


def test_missing_uan_is_left_out_of_ecr_with_a_warning():
    pack = build_pack([w(), w(name="No Uan", uan=None, ip=None)], 2026, 10, "TN", P)
    assert len(pack.ecr_text.strip().splitlines()) == 1
    assert any("No Uan" in x and "UAN" in x for x in pack.warnings)


def test_ecr_line_format():
    pack = build_pack([w()], 2026, 10, "TN", P)
    assert pack.ecr_text == "100000000001#~#Ravi Kumar#~#20800#~#20800#~#20800#~#20800#~#2496#~#1733#~#763#~#5#~#0\n"


def test_register_csv_is_safe_from_formula_injection():
    pack = build_pack([w(name="=HYPERLINK(1)")], 2026, 10, "TN", P)
    assert "'=HYPERLINK(1)" in pack.register_csv
    assert pack.register_csv.splitlines()[0].startswith("Name,UAN,ESIC IP")


def test_ceiling_rise_escalation_prompt():
    pack = build_pack([w()], 2026, 10, "TN", P)
    assert any("25,000" in x and "₹696" in x for x in pack.warnings)


def test_totals_and_due_dates():
    pack = build_pack([w(), w(name="Second", uan="100000000002", ip="1000000002", daily="600")], 2026, 10, "TN", P)
    t = pack.totals
    assert t.workers == 2 and t.gross == Decimal("36400.00")
    assert t.epf_employee == 2496 + 1872
    assert pack.wages_due == date(2026, 11, 7) and pack.pf_esi_due == date(2026, 11, 15)


def test_muster_check():
    muster = parse_muster_csv("name,uan\nRavi Kumar,100000000001\nSelvam,100000000009\n")
    sheet = [w(), w(name="Ravi Kumaar", uan="100000000001", ip=None)]
    with pytest.raises(PackError):  # same UAN twice
        build_pack(sheet, 2026, 10, "TN", P, muster)
    pack = build_pack([w(name="Ravi Kumaar"), w(name="Murugan", uan="100000000003", ip=None)], 2026, 10, "TN", P, muster)
    issues = pack.muster_issues
    assert any("Ravi Kumaar" in x and "Ravi Kumar" in x for x in issues)  # name differs for the same UAN
    assert any("Murugan" in x and "not on the muster roll" in x for x in issues)
    assert any("Selvam" in x and "missing from the wage sheet" in x for x in issues)


def test_parse_wage_csv():
    text = ("Worker Name,UAN,ESIC No,Days,Daily Rate,Allowance,OT Hours\n"
            "Ravi Kumar,100000000001,1000000001,26,800,0,4\n"
            "Selvam,,,20,\"₹ 650\",,\n")
    rows, errors = parse_wage_csv(text)
    assert errors == []
    assert rows[0].ot_hours == Decimal("4") and rows[1].uan is None and rows[1].daily_wage == Decimal("650")
    rows, errors = parse_wage_csv("name,uan,days,daily_wage\nX,12345,26,800\n")
    assert errors and errors[0].line == 2 and "UAN" in errors[0].message


def test_shipped_params_are_sane():
    assert P.epf_employee_pct == Decimal("12") and P.eps_pct == Decimal("8.33")
    assert P.esi_ceiling == Decimal("21000")
    assert P.epf_ceiling_on(date(2026, 9, 16)) == Decimal("15000")
    assert P.epf_ceiling_on(date(2026, 9, 17)) == Decimal("25000")
    assert P.min_wage_tn_on(date(2026, 4, 1)) == Decimal("402.08")


def test_ecr_contributions_follow_the_whole_rupee_epf_wage():
    r = build_pack([w(days=10, daily="417.06")], 2026, 10, "TN", P).rows[0]
    assert r.epf_wages == 4171
    assert (r.epf_employee, r.eps_employer, r.epf_employer_diff) == (501, 347, 154)


def test_csv_with_an_enormous_cell_is_a_row_error_not_a_crash():
    rows, errors = parse_wage_csv("name,paid_days,daily_wage,allowances\nX,26,800," + "9" * 200_000 + "\n")
    assert rows == [] and errors
    with pytest.raises(PackError):
        parse_muster_csv("name,uan\n" + "A" * 200_000 + ",100000000001\n")


def test_muster_uan_and_duplicate_esic_and_control_chars():
    with pytest.raises(PackError, match="UAN"):
        parse_muster_csv("name,uan\nRavi,abc\n")
    with pytest.raises(PackError, match="ESIC"):
        build_pack([w(), w(name="B", uan="100000000002")], 2026, 10, "TN", P)  # same ESIC IP
    with pytest.raises(ValueError):
        w(name="Bad\x00Name")


def test_min_wage_change_warning_only_in_the_revision_month():
    april = build_pack([w()], 2026, 4, "TN", P)
    assert any("changed" in x and "402.08" in x for x in april.warnings)
    july = build_pack([w()], 2026, 7, "TN", P)
    assert not any("changed recently" in x for x in july.warnings)


def test_months_before_the_verified_minimum_wage_row_are_flagged():
    pack = build_pack([w()], 2025, 10, "TN", P)
    assert any("400.46" in x and "not verified" in x for x in pack.warnings)
