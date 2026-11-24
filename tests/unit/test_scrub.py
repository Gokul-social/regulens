import pytest

from src.ask.scrub import ScrubResult, scrub

GSTIN = "27ABCDE1234F1Z5"
PAN = "ABCDE1234F"


def test_gstin_redacted():
    r = scrub(f"My GSTIN is {GSTIN} please check")
    assert "[GSTIN]" in r.text and GSTIN not in r.text
    assert "[PAN]" not in r.text  # the embedded PAN is not separately matched
    assert r.redactions == ["GSTIN"]


def test_gstin_lowercase_redacted():
    r = scrub(GSTIN.lower())
    assert r.text == "[GSTIN]"


def test_pan_redacted():
    r = scrub(f"PAN {PAN} filed")
    assert "[PAN]" in r.text and PAN not in r.text


def test_pan_lowercase_redacted():
    r = scrub("my pan is abcde1234f ok")
    assert "[PAN]" in r.text and "abcde1234f" not in r.text


def test_email_redacted():
    r = scrub("mail owner.name+x@example.co.in now")
    assert "[EMAIL]" in r.text and "example.co.in" not in r.text


def test_ifsc_redacted():
    r = scrub("IFSC SBIN0001234 branch")
    assert "[IFSC]" in r.text and "SBIN0001234" not in r.text


def test_ifsc_lowercase_redacted():
    assert scrub("sbin0001234").text == "[IFSC]"


@pytest.mark.parametrize("value", ["123456789012", "1234 5678 9012", "1234-5678-9012"])
def test_aadhaar_redacted(value):
    r = scrub(f"id {value} here")
    assert r.text == "id [ID] here"
    assert r.redactions == ["ID"]


@pytest.mark.parametrize(
    "value",
    ["9876543210", "98765 43210", "98765-43210", "+91 9876543210",
     "+91-98765 43210", "09876543210", "+919876543210"],
)
def test_phone_redacted(value):
    r = scrub(f"call {value} today")
    assert r.text == "call [PHONE] today"
    assert r.redactions == ["PHONE"]


def test_bank_account_redacted():
    r = scrub("a/c 123456789012345 at bank")
    assert r.text == "a/c [ACCOUNT] at bank"


def test_thirteen_digit_number_is_account_not_partial_id():
    r = scrub("1234567890123")
    assert r.text == "[ACCOUNT]"
    assert r.redactions == ["ACCOUNT"]


def test_section_numbers_and_years_survive():
    q = "Is ITC blocked under section 17(5) for FY 2025-26?"
    assert scrub(q).text == q
    assert scrub(q).redactions == []


@pytest.mark.parametrize("q", ["section 194C applies?", "Rule 37A of CGST rules", "FY 2025-26"])
def test_legal_references_survive(q):
    assert scrub(q).text == q


def test_amount_with_commas_survives():
    q = "Turnover is ₹2,00,00,000 or 20000000 or 1500.50 this year"
    assert scrub(q).text == q


def test_known_name_whole_word_only():
    r = scrub("Demo Fabricators bought fabrication goods", ["Demo Fabricators"])
    assert r.text == "[NAME] bought fabrication goods"
    assert scrub("fabrication only", ["Fab"]).text == "fabrication only"


def test_known_name_case_insensitive_longest_first_and_escaped():
    r = scrub("demo fabricators (india) and Demo", ["Demo", "Demo Fabricators (India)"])
    assert r.text == "[NAME] and [NAME]"


def test_short_names_skipped_and_generic_words_survive():
    r = scrub("Engineers at AB need Fabricators", ["AB", " ", "Demo Engineers"])
    assert r.text == "Engineers at AB need Fabricators"


def test_redactions_hold_labels_not_values():
    r = scrub(f"phone 9876543210, gstin {GSTIN}", ["Ramesh"])
    assert r.redactions == ["PHONE", "GSTIN"]
    assert all(v not in " ".join(r.redactions) for v in ("9876543210", GSTIN))


def test_redactions_in_order_of_occurrence():
    r = scrub(f"{GSTIN} then 9876543210 then Ramesh then a@b.com", ["Ramesh"])
    assert r.redactions == ["GSTIN", "PHONE", "NAME", "EMAIL"]


def test_empty_text():
    r = scrub("")
    assert r == ScrubResult(text="", redactions=[])


@pytest.mark.parametrize(
    "q",
    [
        "my aadhaar 1234 5678 9012 2 times",
        "No. 1 1234 5678 9012",
        "virtual id 9123 4567 8901 2345",
        "card 1234 5678 9012 3456",
        "a/c 1234 5678 9012 345",
    ],
)
def test_grouped_digit_runs_leave_no_group_behind(q):
    r = scrub(q)
    assert not any(g in r.text for g in ("1234", "5678", "9012", "3456", "9123", "4567", "8901", "2345"))
    assert r.redactions == ["ID"]


@pytest.mark.parametrize(
    "q", ["0", "5 9876543210", "x0 27ABCDE1234F1Z5", "\ue000\ue001 a", "\ue0000\ue001 9876543210"]
)
def test_placeholder_characters_in_input_are_harmless(q):
    r = scrub(q)
    assert "\ue000" not in r.text and "\ue001" not in r.text
    assert len(r.redactions) <= 1


def test_injected_marker_gives_single_label():
    assert scrub("\ue000" + "0\ue001 27ABCDE1234F1Z5").redactions == ["GSTIN"]
    assert scrub("\ue0000\ue001 9876543210").redactions == ["PHONE"]
    assert scrub("x0 27ABCDE1234F1Z5").redactions == ["GSTIN"]
    assert scrub("5 9876543210").redactions == ["PHONE"]
    assert scrub("0").text == "0"


@pytest.mark.parametrize("value", ["987-654-3210", "98 76 54 32 10", "+91 (987) 654 3210"])
def test_phone_with_arbitrary_separators(value):
    assert scrub(f"call {value} now").text == "call [PHONE] now"


def test_decimal_amount_not_turned_into_phone():
    q = "paid 9876543210.50 total"
    assert scrub(q).text == q


@pytest.mark.parametrize("q", ["gstin27ABCDE1234F1Z5", "PAN_ABCDE1234F", "pan ABCDE1234F", "my pan is abcde1234f."])
def test_glued_prefix_ids_redacted(q):
    r = scrub(q)
    assert "1234" not in r.text
    assert r.redactions and r.redactions[0] in {"GSTIN", "PAN"}


def test_known_names_plain_string_guarded():
    assert scrub("Ramesh Kumar", "Ramesh Kumar").text == "[NAME]"


@pytest.mark.parametrize(
    "q",
    [
        "notice under section 73(10) 2023-24",
        "time limit u/s 74(10) 2018-19",
        "Section 7(1) 2017-2018",
        "Section 9(5) 2023-2024",
    ],
)
def test_section_and_fy_never_read_as_phone(q):
    assert scrub(q).text == q


@pytest.mark.parametrize(
    "q", ["sureshkumar1985s@gmail.com", "ramesh.kumar1985s@gmail.com"]
)
def test_email_with_pan_like_local_part(q):
    r = scrub(q)
    assert r.text == "[EMAIL]" and r.redactions == ["EMAIL"]


def test_parenthesised_phone_keeps_outer_parens():
    assert scrub("(9876543210)").text == "([PHONE])"


@pytest.mark.parametrize("q", ["Invoice2024A", "CIRCULAR1234X", "Delhi0110001", "hello0world1"])
def test_letter_glued_words_survive(q):
    assert scrub(q).text == q


def test_id_groups_with_repeated_separators():
    assert scrub("1234  5678  9012").text == "[ID]"
    assert scrub("1234 - 5678 - 9012").text == "[ID]"


def test_udyam_redacted_before_digit_rules():
    r = scrub("Udyam no udyam-tn-01-1234567 registered")
    assert r.text == "Udyam no [UDYAM] registered"
    assert r.redactions == ["UDYAM"]


@pytest.mark.parametrize(
    "raw", ["UDYAM TN 01 1234567", "udyam-tn-01 1234567", "UDYAM TN-01-1234567", "Udyam-TN 01-1234567"]
)
def test_udyam_with_spaces_redacted(raw):
    r = scrub(f"reg {raw} done")
    assert r.text == "reg [UDYAM] done"
    assert "1234567" not in r.text
