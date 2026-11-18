import json

import pytest

from src.business.demo import DEMO_PROFILE
from src.business.models import BusinessProfile
from src.compliance.obligations import applies, load_obligations


def _profile(**kw) -> BusinessProfile:
    base = DEMO_PROFILE.model_dump()
    base.update(kw)
    return BusinessProfile(**base)


def _ids(profile: BusinessProfile) -> set[str]:
    return {ob.id for ob in load_obligations() if applies(ob, profile)}


def _by_id(oid: str):
    return next(ob for ob in load_obligations() if ob.id == oid)


def test_seed_loads_16_rows_unique_ids():
    obs = load_obligations()
    assert len(obs) == 16
    assert len({o.id for o in obs}) == 16
    assert all(o.source_url.startswith("https://") for o in obs)


def test_unknown_applies_if_key_rejected(tmp_path):
    row = json.loads(json.dumps([_row("x1", {"colour": "red"})]))
    path = tmp_path / "r.json"
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="x1.*colour"):
        load_obligations(path)


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps([_row("dup", {}), _row("dup", {})]))
    with pytest.raises(ValueError, match="dup"):
        load_obligations(path)


def test_gstr9_applies_above_2cr_only():
    ob = _by_id("gstr9_annual")
    assert applies(ob, _profile(turnover_inr=20000000)) is False
    assert applies(ob, _profile(turnover_inr=20000001)) is True


def test_qrmp_business_gets_quarterly_not_monthly():
    ids = _ids(_profile(gst_scheme="qrmp"))
    assert {"gstr1_qrmp", "gstr3b_qrmp_tn", "pmt06_qrmp"} <= ids
    assert not {"gstr1_monthly", "gstr3b_monthly"} & ids


def test_esi_threshold_10():
    ob = _by_id("esi_monthly")
    assert applies(ob, _profile(employee_count=9)) is False
    assert applies(ob, _profile(employee_count=10)) is True


def test_demo_profile_applicable_set():
    assert _ids(DEMO_PROFILE) == {
        "gstr1_monthly", "gstr3b_monthly", "gstr9_annual", "tds_deposit", "tds_return_140",
        "advance_tax", "tax_audit_report", "itr_audit", "epf_monthly", "esi_monthly",
        "wages_by_7th", "tn_pt_h1", "tn_lwf",
    }  # fmt: skip


def test_schedule_shapes_and_fy_offset():
    assert _by_id("tds_deposit").schedule.overrides == {"3": "04-30"}
    dates = _by_id("tds_return_140").schedule.dates
    assert [d.fy_offset for d in dates] == [0, 0, 0, -1]
    assert _by_id("pmt06_qrmp").schedule.period_months == [4, 5, 7, 8, 10, 11, 1, 2]


def _row(oid, applies_if):
    return {
        "id": oid, "name": oid, "domain": "gst",
        "schedule": {"kind": "quarterly", "day": 13},
        "applies_if": applies_if, "effective_from": "2017-07-01", "effective_to": None,
        "confidence": "secondary_only", "source_url": "https://www.gst.gov.in/",
    }  # fmt: skip


def _bad_row(applies_if):
    return {
        "id": "x1", "name": "X", "domain": "gst",
        "schedule": {"kind": "monthly", "day": 20},
        "applies_if": applies_if, "effective_from": "2017-07-01",
        "confidence": "verified_primary", "source_url": "https://example.com",
    }


@pytest.mark.parametrize(
    "applies_if",
    [
        {"min_employees": "20"},
        {"gst_registered": "true"},
        {"min_employees": True},
        {"turnover_above_inr": 1.5},
        {"gst_scheme": 1},
        {"legal_form_in": "proprietorship"},
        {"legal_form_in": [1]},
    ],
)
def test_wrong_applies_if_value_type_rejected(tmp_path, applies_if):
    path = tmp_path / "r.json"
    path.write_text(json.dumps([_bad_row(applies_if)]))
    with pytest.raises(ValueError, match=r"x1.*" + next(iter(applies_if))):
        load_obligations(path)
