import importlib.util
import json
from pathlib import Path

import pytest
from pypdf import PdfReader, PdfWriter

from src.legal.manifest import load_manifest
from src.legal.pdf_import import extract_text, import_pdf, main, split_sections

_spec = importlib.util.spec_from_file_location(
    "make_pdf", Path(__file__).parent.parent / "fixtures" / "pdf" / "make_pdf.py"
)
make_pdf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_pdf)

PAGE_1 = [
    "1. Short title and commencement.-(1) This Sample Act may be called the Sample Act.",
    "(2) It shall come into force on a date the Government may appoint by notice in the",
    "official journal, and different dates may be appointed for different provisions.",
    "2. Definitions.-(1) In this Sample Act, unless the context otherwise requires,",
    "(a) example means a made-up term used only for testing the importer.",
]
PAGE_2 = [
    "(b) widget means another made-up term that has no meaning in real law at all.",
    "2A. Sample levy.-A levy of an imaginary amount may be charged on every widget",
    "that is made up for the purpose of exercising this test fixture thoroughly.",
]


def _write(tmp_path, pages, name="sample.pdf"):
    path = tmp_path / name
    path.write_bytes(make_pdf.build_pdf(pages))
    return path


@pytest.fixture
def sample_pdf(tmp_path):
    return _write(tmp_path, [PAGE_1, PAGE_2])


def test_builder_round_trips_through_pypdf(sample_pdf):
    text = PdfReader(str(sample_pdf)).pages[0].extract_text()
    for line in PAGE_1:
        assert line in text


def test_split_sections_basic(sample_pdf):
    sections = split_sections(extract_text(sample_pdf))
    assert [s[0] for s in sections] == ["1", "2", "2A"]
    assert [s[1] for s in sections] == ["Short title and commencement", "Definitions", "Sample levy"]
    assert "(2) It shall come into force" in sections[0][2]
    assert "widget means" in sections[1][2]


def test_running_header_removed(tmp_path):
    pages = []
    for i in range(4):
        word = ["Alpha", "Bravo", "Charlie", "Delta"][i]
        body = [f"{i + 1}. {word} heading.-Body text about {word.lower()} " + "x" * 40]
        pages.append(["SAMPLE ACT, 2099", *body, f"Page {i + 1} of 4"])
    text = extract_text(_write(tmp_path, pages))
    assert "SAMPLE ACT" in text  # the extractor itself leaves it
    sections = split_sections(text)
    assert [s[0] for s in sections] == ["1", "2", "3", "4"]
    assert all("SAMPLE ACT" not in s[2] and "Page" not in s[2] for s in sections)


def test_scanned_pdf_rejected(tmp_path):
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    path = tmp_path / "scan.pdf"
    with path.open("wb") as fh:
        writer.write(fh)
    with pytest.raises(ValueError, match="scanned PDF"):
        extract_text(path)


def test_import_pdf_writes_documents(tmp_path, sample_pdf):
    entry = next(e for e in load_manifest() if e.key == "it-act-2025")
    out = tmp_path / "india"
    assert import_pdf(entry, sample_pdf, out, source_url="https://example.invalid/act.pdf") == 3
    files = sorted((out / "pdf" / "it-act-2025").glob("*.json"))
    assert [f.name for f in files] == ["s0001.json", "s0002.json", "s0003.json"]
    doc = json.loads(files[2].read_text(encoding="utf-8"))
    assert doc["doc_id"] == "it-act-2025-s2a"
    assert doc["title"] == f"{entry.short_title}, Section 2A: Sample levy"
    assert doc["source_url"] == "https://example.invalid/act.pdf"
    assert doc["confidence"] == entry.confidence


def test_import_pdf_rejects_no_sections_and_duplicates(tmp_path):
    entry = next(e for e in load_manifest() if e.key == "it-act-2025")
    prose = _write(tmp_path, [["Just prose with no numbered headings. " * 3] * 8], "prose.pdf")
    with pytest.raises(ValueError, match="no numbered sections"):
        import_pdf(entry, prose, tmp_path / "o", source_url="u")
    dup = _write(tmp_path, [PAGE_1 + ["2. Definitions again.-Second copy of the same number, made up."]], "dup.pdf")
    with pytest.raises(ValueError, match="duplicate section number.*2"):
        import_pdf(entry, dup, tmp_path / "o", source_url="u")


def test_cli_rejects_indiacode_key(tmp_path, sample_pdf, capsys):
    key = next(e.key for e in load_manifest() if e.source == "indiacode")
    code = main(["--key", key, "--pdf", str(sample_pdf), "--source-url", "u", "--data-dir", str(tmp_path)])
    assert code == 1
    assert "not 'pdf'" in capsys.readouterr().err


def test_cli_errors_and_success(tmp_path, sample_pdf, capsys):
    base = ["--source-url", "u", "--data-dir", str(tmp_path)]
    assert main(["--key", "nope", "--pdf", str(sample_pdf), *base]) == 1
    assert "unknown manifest key" in capsys.readouterr().err
    assert main(["--key", "it-act-2025", "--pdf", str(tmp_path / "missing.pdf"), *base]) == 1
    assert "not found" in capsys.readouterr().err
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    scan = tmp_path / "scan.pdf"
    with scan.open("wb") as fh:
        writer.write(fh)
    assert main(["--key", "it-act-2025", "--pdf", str(scan), *base]) == 1
    assert "scanned PDF" in capsys.readouterr().err
    assert main(["--key", "it-act-2025", "--pdf", str(sample_pdf), *base]) == 0
    assert len(list((tmp_path / "india" / "pdf" / "it-act-2025").glob("*.json"))) == 3


def test_clause_marker_lines_kept(tmp_path):
    words = ["Alpha", "Bravo", "Charlie", "Delta"]
    pages = []
    for i, w in enumerate(words):
        lines = [f"{i + 1}. {w} heading.-Body text about {w.lower()} " + "x" * 40]
        lines += ["(1)", "(a)", "Provided that", f"Filler line about {w.lower()} one.",
                  f"Filler line about {w.lower()} two.", f"Filler line about {w.lower()} three."]
        if i == 1:
            lines.insert(0, "(1)")
        pages.append(lines)
    sections = split_sections(extract_text(_write(tmp_path, pages)))
    assert [s[0] for s in sections] == ["1", "2", "3", "4"]
    for _, _, body in sections:
        assert "(1)" in body and "(a)" in body and "Provided that" in body


def test_non_pdf_rejected_and_cli_exits_1(tmp_path, capsys):
    bad = tmp_path / "bad.pdf"
    bad.write_text("this is not a pdf")
    with pytest.raises(ValueError, match="not a readable PDF"):
        extract_text(bad)
    code = main(["--key", "it-act-2025", "--pdf", str(bad), "--source-url", "u", "--data-dir", str(tmp_path)])
    assert code == 1
    assert "not a readable PDF" in capsys.readouterr().err


def test_reimport_removes_stale_files(tmp_path, sample_pdf):
    entry = next(e for e in load_manifest() if e.key == "it-act-2025")
    out = tmp_path / "india"
    import_pdf(entry, sample_pdf, out, source_url="u")
    smaller = _write(tmp_path, [PAGE_1], "smaller.pdf")
    assert import_pdf(entry, smaller, out, source_url="u") == 2
    names = sorted(f.name for f in (out / "pdf" / "it-act-2025").glob("*.json"))
    assert names == ["s0001.json", "s0002.json"]


def _body(label: str) -> str:
    return f"{label} Body text about an imaginary {label.lower()} rule, made up for the test fixture."


def test_toc_is_skipped_and_bodies_kept(tmp_path):
    toc = [
        "ARRANGEMENT OF SECTIONS",
        "1. Short title.-",
        "2. Definitions.-",
        "3. Imaginary charge.-",
    ]
    body = [
        f"1. Short title.-{_body('Alpha')}",
        f"2. Definitions.-{_body('Bravo')}",
        f"3. Imaginary charge.-{_body('Charlie')}",
    ]
    sections = split_sections(extract_text(_write(tmp_path, [toc, body], "toc.pdf")))
    assert [s[0] for s in sections] == ["1", "2", "3"]
    assert all("Body text" in s[2] for s in sections)
    entry = next(e for e in load_manifest() if e.key == "it-act-2025")
    assert import_pdf(entry, tmp_path / "toc.pdf", tmp_path / "o", source_url="u") == 3


def test_repeated_number_keeps_occurrence_with_body_without_arrangement_heading(tmp_path):
    lines = [
        "1. Short title.-",
        f"1. Short title.-{_body('Alpha')}",
        f"2. Definitions.-{_body('Bravo')}",
    ]
    sections = split_sections(extract_text(_write(tmp_path, [lines], "rep.pdf")))
    assert [s[0] for s in sections] == ["1", "2"]
    assert "Body text" in sections[0][2]


def test_schedule_is_cut_and_logged(tmp_path, caplog):
    lines = [
        f"1. Short title.-{_body('Alpha')}",
        f"2. Definitions.-{_body('Bravo')}",
        "THE FIRST SCHEDULE",
        f"3. Looks like a section.-{_body('Schedule')}",
    ]
    path = _write(tmp_path, [lines], "sched.pdf")
    assert [s[0] for s in split_sections(extract_text(path))] == ["1", "2"]
    entry = next(e for e in load_manifest() if e.key == "it-act-2025")
    with caplog.at_level("INFO"):
        assert import_pdf(entry, path, tmp_path / "o", source_url="u") == 2
    assert "dropped" in caplog.text and "Schedule" in caplog.text


def test_notification_imported_as_single_document(tmp_path):
    base = next(e for e in load_manifest() if e.key == "it-act-2025")
    entry = base.model_copy(
        update={"key": "demo-notif", "doc_type": "notification", "notification_no": "99/2099",
                "short_title": "Demo notification"}
    )
    path = _write(tmp_path, [PAGE_1, PAGE_2], "notif.pdf")
    assert import_pdf(entry, path, tmp_path / "o", source_url="u") == 1
    files = list((tmp_path / "o" / "pdf" / "demo-notif").glob("*.json"))
    assert len(files) == 1
    doc = json.loads(files[0].read_text(encoding="utf-8"))
    assert doc["doc_id"] == "demo-notif"
    assert doc["title"] == "Demo notification, 99/2099"
    assert "widget means" in doc["text"] and "Sample levy" in doc["text"]


def test_extended_section_numbers(tmp_path):
    lines = [
        f"80JJAA. Imaginary deduction.-{_body('Alpha')}",
        f"115BAC. Imaginary regime.-{_body('Bravo')}",
        f"80-IA. Imaginary infrastructure.-{_body('Charlie')}",
    ]
    sections = split_sections(extract_text(_write(tmp_path, [lines], "nums.pdf")))
    assert [s[0] for s in sections] == ["80JJAA", "115BAC", "80-IA"]
    entry = next(e for e in load_manifest() if e.key == "it-act-2025")
    import_pdf(entry, tmp_path / "nums.pdf", tmp_path / "o", source_url="u")
    ids = {json.loads(f.read_text())["doc_id"] for f in (tmp_path / "o" / "pdf" / "it-act-2025").glob("*.json")}
    assert "it-act-2025-s80-ia" in ids and "it-act-2025-s80jjaa" in ids


def test_hyphen_inside_heading_word_does_not_cut():
    lines = [
        f"1. Charge of income-tax.—{_body('Alpha')}",
        f"2. Plain heading – {_body('Bravo')}",
    ]
    sections = split_sections("\n".join(lines))
    assert sections[0][1] == "Charge of income-tax"
    assert sections[1][1] == "Plain heading"


def _real(label: str) -> str:
    """A body comfortably over 120 characters."""
    return _body(label) + " " + "More imaginary words fill the body out to a realistic length for tests."


def _entry():
    return next(e for e in load_manifest() if e.key == "it-act-2025")


def test_toc_with_spaced_en_dash_heading_keeps_body():
    toc = [
        "ARRANGEMENT OF SECTIONS",
        "1. Short title.-",
        "2. Imaginary levy – general provisions.",
        "3. Definitions.-",
        "THE FIRST SCHEDULE",
    ]
    body = [f"1. Short title.-{_real('Alpha')}", f"2. Imaginary levy – {_real('Bravo')}",
            f"3. Definitions.-{_real('Charlie')}"]
    sections = split_sections("\n".join(toc + body))  # fixture PDFs are latin-1 only
    assert [s[0] for s in sections] == ["1", "2", "3"]
    assert all("Body text" in s[2] for s in sections)


def test_dash_ending_toc_with_schedule_list_keeps_act(tmp_path, caplog):
    toc = ["ARRANGEMENT OF SECTIONS", "1. Short title.-", "2. Definitions.-", "THE FIRST SCHEDULE",
           "THE SECOND SCHEDULE", "THE THIRD SCHEDULE"]
    body = [f"1. Short title.-{_real('Alpha')}", f"2. Definitions.-{_real('Bravo')}"]
    sections = split_sections(extract_text(_write(tmp_path, [toc, body], "b.pdf")))
    assert [s[0] for s in sections] == ["1", "2"]
    assert all("Body text" in s[2] for s in sections)


def test_chapter_lines_in_toc_do_not_end_toc(tmp_path):
    toc = ["ARRANGEMENT OF SECTIONS", "CHAPTER I", "PRELIMINARY", "1. Short title.-",
           "CHAPTER II", "ADMINISTRATION", "2. Definitions.-", "THE FIRST SCHEDULE"]
    body = [f"1. Short title.-{_real('Alpha')}", f"2. Definitions.-{_real('Bravo')}"]
    sections = split_sections(extract_text(_write(tmp_path, [toc, body], "c.pdf")))
    assert [s[0] for s in sections] == ["1", "2"]
    assert all("Body text" in s[2] for s in sections)
    assert import_pdf(_entry(), tmp_path / "c.pdf", tmp_path / "o", source_url="u") == 2


def test_toc_only_pdf_is_refused(tmp_path):
    toc = ["ARRANGEMENT OF SECTIONS", "1. Short title.-", "2. Definitions.-", "3. Levy.-",
           "THE FIRST SCHEDULE",
           "padding text so the pdf has enough characters to count as text "
           "padding text so the pdf has enough characters to count as text padding"]
    path = _write(tmp_path, [toc], "toc_only.pdf")
    with pytest.raises(ValueError, match="body never started"):
        import_pdf(_entry(), path, tmp_path / "o", source_url="u")


def test_mostly_empty_bodies_refused(tmp_path):
    toc = ["x " * 100, "ARRANGEMENT OF SECTIONS", "1. Alpha.-", "2. Bravo.-", "3. Charlie.-", "4. Delta.-"]
    lines = toc + ["1. Alpha.-", "2. Bravo.-", f"3. Charlie.-{_real('Charlie')}", "4. Delta.-"]
    path = _write(tmp_path, [lines], "empty.pdf")
    with pytest.raises(ValueError, match="empty"):
        import_pdf(_entry(), path, tmp_path / "o", source_url="u")


def test_cut_logged_at_warning_with_line_and_count(caplog):
    text = "\n".join([f"1. Alpha.-{_real('Alpha')}", "THE FIRST SCHEDULE", "junk after the cut"])
    with caplog.at_level("WARNING"):
        split_sections(text)
    rec = [r for r in caplog.records if r.levelname == "WARNING"]
    assert rec and "THE FIRST SCHEDULE" in rec[0].getMessage() and "36" in rec[0].getMessage()


def test_schedule_prose_does_not_cut():
    text = "\n".join([
        f"1. Alpha.-{_real('Alpha')} as listed in",
        "the Third Schedule.",
        "2. Bravo.-The Schedule may be amended by notification. " + _real("Bravo"),
        "3. Charlie.-" + _real("Charlie"),
        "The Third Schedule.",
    ])
    assert [s[0] for s in split_sections(text)] == ["1", "2", "3"]


@pytest.mark.parametrize("heading", ["THE THIRD SCHEDULE", "SCHEDULE II", "THE SCHEDULE"])
def test_uppercase_schedule_headings_cut(heading):
    text = "\n".join([f"1. Alpha.-{_real('Alpha')}", f"2. Bravo.-{_real('Bravo')}", heading,
                      f"3. Fake.-{_real('Fake')}"])
    assert [s[0] for s in split_sections(text)] == ["1", "2"]


def _period_toc(n=5, extra=()):
    names = ["Short title", "Definitions", "Levy", "Rate", "Returns", "Appeals", "Powers", "Rules",
             "Savings", "Repeal", "Transition"]
    return ["ARRANGEMENT OF SECTIONS", *extra, *[f"{k}. {names[k - 1]}." for k in range(1, n + 1)]]


def _body_lines(n=5):
    return [f"{k}. Heading{k}.-{_real('S' + str(k))}" for k in range(1, n + 1)]


def _assert_full(sections, n):
    assert [s[0] for s in sections] == [str(k) for k in range(1, n + 1)]
    assert all(len(s[2]) >= 120 and "Body text" in s[2] for s in sections)


def test_period_toc_with_one_en_dash_entry_keeps_all_bodies():
    toc = _period_toc(5)
    toc[3] = "3. Imaginary levy \u2013 general provisions."
    toc.append("THE FIRST SCHEDULE.")
    _assert_full(split_sections("\n".join(toc + _body_lines(5))), 5)


def test_dash_heading_at_toc_entry_ten_keeps_s1_to_s10():
    toc = _period_toc(10)
    toc[10] = "10. Imaginary repeal \u2013 general provisions."
    _assert_full(split_sections("\n".join(toc + _body_lines(10))), 10)


def test_pure_period_toc_and_chapter_lines():
    chapters = ["CHAPTER I", "PRELIMINARY"]
    for toc in (_period_toc(4), _period_toc(4, chapters) + ["CHAPTER II", "ADMINISTRATION"]):
        _assert_full(split_sections("\n".join(toc + ["THE FIRST SCHEDULE"] + _body_lines(4))), 4)


def test_period_toc_then_body_then_schedule_with_numbered_paragraphs(tmp_path):
    sched = ["THE FIRST SCHEDULE", "1. Schedule paragraph one is only a list entry.",
             "2. Schedule paragraph two is only a list entry.",
             "3. Schedule paragraph three is only a list entry."]
    text = "\n".join(_period_toc(3) + ["THE FIRST SCHEDULE"] + _body_lines(3) + sched)
    _assert_full(split_sections(text), 3)
    # same through import_pdf (plain ASCII text in a PDF)
    path = _write(tmp_path, [_period_toc(3) + ["THE FIRST SCHEDULE"] + _body_lines(3) + sched], "p.pdf")
    assert import_pdf(_entry(), path, tmp_path / "o", source_url="u") == 3


def test_arrangement_of_rules_and_contents_headings():
    for heading in ("ARRANGEMENT OF RULES", "CONTENTS", "Arrangement of Regulations"):
        toc = _period_toc(3)
        toc[0] = heading
        # the Schedule line makes this discriminate: an unrecognised heading means
        # no TOC mode, so the TOC's Schedule line would cut the whole Act
        _assert_full(split_sections("\n".join(toc + ["THE FIRST SCHEDULE"] + _body_lines(3))), 3)


def test_toc_with_no_body_raises_clear_error(tmp_path):
    text = "\n".join(_period_toc(4))
    with pytest.raises(ValueError, match="body never started"):
        split_sections(text)


def test_no_toc_short_rules_with_one_line_provisions_import(tmp_path):
    lines = ["4. Form.\u2014The return shall be in Form A.", "5. Time.\u2014Within ten days.",
             "6. Fee.\u2014No fee is payable."]
    sections = split_sections("\n".join(lines))
    assert [s[0] for s in sections] == ["4", "5", "6"]
    path = _write(tmp_path, [[ln.replace("\u2014", "-") for ln in lines] + ["pad " * 60]], "r.pdf")
    assert import_pdf(_entry(), path, tmp_path / "o", source_url="u") == 3


LONG_TITLE = [
    "THE IMAGINARY TEST ACT, 2099", "ACT NO. 99 OF 2099", "[1st January, 2099.]",
    "An Act to provide for imaginary levies and other matters made up for the test fixture.",
    "BE it enacted by Parliament in the Seventieth Year of the Republic of India as follows:\u2014",
]


def _assert_clean(sections, n):
    _assert_full(sections, n)
    joined = "\n".join(s[2] for s in sections)
    for junk in ("CHAPTER", "ARRANGEMENT", "BE it enacted", "ACT NO"):
        assert junk not in joined


def test_wrapped_toc_entry_long_chapter_title_and_wrapped_dash_heading():
    wrapped = ["1. Short title and a very long wrapped heading that keeps going on and on", "and on across a second line of the table of contents for this imaginary",
               "Act and finally a third line.", "2. Definitions."]
    chapter = ["1. Short title.", "CHAPTER II", "OFFENCES AND PENALTIES AND OTHER VERY LONG IMAGINARY CHAPTER TITLE "
               "THAT GOES ON AND ON AND ON FOR WELL OVER ONE HUNDRED AND TWENTY CHARACTERS", "2. Definitions."]
    dash = ["1. Short title.", "2. Imaginary levy \u2013 general provisions", "that wraps onto a second line of the TOC and then keeps going for a while, "
            "and then a third line to be long enough.", "3. Third."]
    for toc, n in ((wrapped, 2), (chapter, 2), (dash, 3)):
        text = "\n".join(["ARRANGEMENT OF SECTIONS", *toc, "THE FIRST SCHEDULE", "THE SECOND SCHEDULE"] + _body_lines(n))
        _assert_clean(split_sections(text), n)


@pytest.mark.parametrize("dash_toc", [False, True])
@pytest.mark.parametrize("with_schedule", [False, True])
def test_long_title_and_enacting_formula_between_toc_and_s1(dash_toc, with_schedule):
    suffix = ".-" if dash_toc else "."
    toc = ["ARRANGEMENT OF SECTIONS", *[f"{k}. Name{k}{suffix}" for k in range(1, 6)]]
    if with_schedule:
        toc.append("THE FIRST SCHEDULE")
    _assert_clean(split_sections("\n".join(toc + LONG_TITLE + _body_lines(5))), 5)


def test_short_last_section_keeps_real_text_not_preamble():
    toc = ["ARRANGEMENT OF SECTIONS", *[f"{k}. Name{k}." for k in range(1, 6)]]
    body = _body_lines(4) + ["5. Rules.\u2014[Omitted.]"]
    sections = split_sections("\n".join(toc + LONG_TITLE + body))
    assert [s[0] for s in sections] == ["1", "2", "3", "4", "5"]
    assert sections[4][2] == "[Omitted.]"


def test_unparseable_body_after_toc_raises():
    toc = _period_toc(3)
    body = [f"{k} . Heading.-{_real('X')}" for k in range(1, 4)]
    with pytest.raises(ValueError, match="body never started"):
        split_sections("\n".join(toc + body))


def test_contents_line_inside_body_does_not_start_toc():
    lines = [f"{k}. Heading{k}.-{'Short.' if k > 2 else _real('S')}" for k in range(1, 6)]
    text = "\n".join(lines[:2] + ["Contents"] + lines[2:])
    assert [s[0] for s in split_sections(text)] == ["1", "2", "3", "4", "5"]
