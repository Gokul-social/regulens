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


# ---- Fix round 4: layout-independent safety (coverage, cover pages, dry run) ----


def _import_text(monkeypatch, tmp_path, lines, **kwargs):
    """import_pdf on plain text (keeps Unicode dashes; fixture PDFs are latin-1 only)."""
    monkeypatch.setattr("src.legal.pdf_import.extract_text", lambda _path: "\n".join(lines))
    return import_pdf(_entry(), tmp_path / "x.pdf", tmp_path / "o", source_url="u", **kwargs)


def _written(tmp_path):
    return sorted((tmp_path / "o" / "pdf" / "it-act-2025").glob("s*.json"))


def _em_body(start, end):
    return [f"{k}. Heading{k}.—{_real('S' + str(k))}" for k in range(start, end + 1)]


WRAPPED_S1 = ["1. Short title, extent and", f"commencement.—{_real('S1')}"]


def test_toc_with_wrapped_s1_heading_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=r"missing: 1\b"):
        _import_text(monkeypatch, tmp_path, _period_toc(5) + LONG_TITLE + WRAPPED_S1 + _em_body(2, 5))
    assert not _written(tmp_path)


def test_toc_with_wrapped_s1_to_s3_headings_is_refused(monkeypatch, tmp_path):
    wrapped = []
    for k in (1, 2, 3):
        wrapped += [f"{k}. Wrapped heading number {k} of the", f"imaginary Act.—{_real('S' + str(k))}"]
    with pytest.raises(ValueError, match=r"missing: 1, 2, 3\b"):
        _import_text(monkeypatch, tmp_path, _period_toc(5) + wrapped + _em_body(4, 5))


def test_toc_numbers_that_differ_from_body_are_refused(monkeypatch, tmp_path):
    toc = ["ARRANGEMENT OF SECTIONS", "10. Ten.", "11. Eleven.", "12. Twelve."]
    with pytest.raises(ValueError, match=r"missing: 1, 2, 3\b"):
        _import_text(monkeypatch, tmp_path, toc + _em_body(1, 3) + _em_body(10, 12))


def test_no_toc_wrapped_s1_heading_is_refused(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match=r"before the first section were not imported: 1\b"):
        _import_text(monkeypatch, tmp_path, WRAPPED_S1 + _em_body(2, 5))


def test_no_toc_gazette_preamble_without_numbered_lines_still_imports(monkeypatch, tmp_path):
    preamble = ["MINISTRY OF IMAGINARY AFFAIRS", "NOTIFICATION", "New Delhi, the 1st April, 2099",
                "G.S.R. 123(E).—In exercise of the powers conferred by section 10 of the Imaginary Act,",
                "the Central Government hereby makes the following rules, namely:—"]
    assert _import_text(monkeypatch, tmp_path, preamble + _em_body(1, 4)) == 4


SCHEDULE_PARAS = ["THE FIRST SCHEDULE", "[See section 3]",
                  f"1. Interpretation.—In this Schedule {_real('P1')}",
                  f"2. Application.—This Schedule {_real('P2')}"]


@pytest.mark.parametrize("toc", [
    ["ARRANGEMENT OF SECTIONS", "1.", "Short title.", "2.", "Definitions.", "3.", "Levy."],
    ["ARRANGEMENT OF SECTIONS", "1 Short title", "2 Definitions", "3 Levy"],
    ["CONTENTS", "CHAPTER I PRELIMINARY", "CHAPTER II LEVY"],
    ["ARRANGEMENT OF RULES", "Rule 1. Short title.", "Rule 2. Definitions.", "Rule 3. Fee."],
], ids=["numbers-on-own-lines", "no-period", "chapters-only", "rule-prefix"])
def test_unrecorded_toc_numbers_with_body_schedule_are_refused(monkeypatch, tmp_path, toc):
    lines = toc + ["THE FIRST SCHEDULE"] + _em_body(1, 3) + SCHEDULE_PARAS
    with pytest.raises(ValueError, match=r"missing: 3\b"):
        _import_text(monkeypatch, tmp_path, lines)
    assert not _written(tmp_path)


def test_toc_heading_after_numbered_cover_lines_is_refused(monkeypatch, tmp_path):
    cover = ["THE IMAGINARY WIDGETS ACT, 2099", "AMENDING ACTS",
             "1. The Imaginary Widgets (Amendment) Act, 2101 – 3 of 2101"]
    lines = cover + _period_toc(5) + ["THE FIRST SCHEDULE."] + _em_body(1, 5)
    msg = "table of contents heading found after section text"
    with pytest.raises(ValueError, match=msg):
        split_sections("\n".join(lines))
    with pytest.raises(ValueError, match=msg):
        _import_text(monkeypatch, tmp_path, lines)


def test_toc_listing_en_dash_schedule_items_is_refused(monkeypatch, tmp_path):
    toc = _period_toc(5) + ["THE FIRST SCHEDULE", "1. Imaginary goods – rates.", "2. Other imaginary goods.",
                            "3. Imaginary services.", "4. Works contracts.", "THE SECOND SCHEDULE"]
    with pytest.raises(ValueError, match=r"missing: 2, 3, 4, 5\b"):
        _import_text(monkeypatch, tmp_path, toc + LONG_TITLE + _em_body(1, 5))


def test_allow_missing_imports_act_with_genuinely_absent_section(monkeypatch, tmp_path):
    lines = _period_toc(5) + LONG_TITLE + _em_body(2, 5)
    with pytest.raises(ValueError, match=r"missing: 1\b.*--dry-run.*--allow-missing 1"):
        _import_text(monkeypatch, tmp_path, lines)
    assert not _written(tmp_path)
    assert _import_text(monkeypatch, tmp_path, lines, allow_missing={"1"}) == 4
    assert len(_written(tmp_path)) == 4


def test_allow_missing_is_case_insensitive(monkeypatch, tmp_path):
    toc = ["ARRANGEMENT OF SECTIONS", "1A. Alpha.", "2. Bravo.", "3. Charlie."]
    lines = toc + _em_body(2, 3)
    with pytest.raises(ValueError, match=r"missing: 1A\b"):
        _import_text(monkeypatch, tmp_path, lines)
    assert _import_text(monkeypatch, tmp_path, lines, allow_missing={"1a"}) == 2


@pytest.mark.parametrize("absent, ok", [((5,), True), ((5, 6), False)], ids=["9-of-10", "8-of-10"])
def test_toc_coverage_threshold_is_ninety_percent(monkeypatch, tmp_path, caplog, absent, ok):
    body = [ln for k, ln in enumerate(_em_body(1, 10), start=1) if k not in absent]
    lines = _period_toc(10) + body
    if ok:
        with caplog.at_level("WARNING"):
            assert _import_text(monkeypatch, tmp_path, lines) == 9
        assert "missing: 5" in caplog.text
    else:
        with pytest.raises(ValueError, match=r"missing: 5, 6\b"):
            _import_text(monkeypatch, tmp_path, lines)


@pytest.mark.parametrize("heading", [["TABLE OF CONTENTS"], ["ARRANGEMENT OF", "SECTIONS"]],
                         ids=["table-of-contents", "split-heading"])
@pytest.mark.parametrize("page_numbers", [False, True])
def test_unrecognised_toc_heading_with_dash_entries_is_refused(monkeypatch, tmp_path, heading, page_numbers):
    entries = [f"{k}. Name{k}.—" + (f" {k + 2}" if page_numbers else "") for k in (1, 2, 3)]
    lines = heading + entries + ["THE FIRST SCHEDULE.", "THE SECOND SCHEDULE."] + _em_body(1, 3)
    with pytest.raises(ValueError, match="no text"):
        _import_text(monkeypatch, tmp_path, lines)


def test_toc_heading_repeated_on_toc_pages_is_not_stripped_as_running_header(monkeypatch, tmp_path):
    names = ["Alpha", "Bravo", "Charlie"]
    pages = [["ARRANGEMENT OF SECTIONS", f"{k}. {names[k - 1]} entry.—", f"filler line {names[k - 1]}"]
             for k in (1, 2, 3)]
    pages[-1].append("THE FIRST SCHEDULE.")
    text = "\f".join("\n".join(p) for p in pages) + "\f" + "\n".join(_em_body(1, 3))
    _assert_full(split_sections(text), 3)


def test_toc_warning_reports_discarded_characters_and_count(caplog):
    toc = ["ARRANGEMENT OF SECTIONS", "CHAPTER I", "1. Short title.", "2. Definitions."]
    with caplog.at_level("WARNING"):
        split_sections("\n".join(toc + _em_body(1, 2)))
    discarded = sum(len(line) for line in toc)
    assert "2 section numbers recorded" in caplog.text
    assert f"{discarded} characters of table-of-contents text discarded" in caplog.text


def test_dry_run_writes_nothing_and_prints_summary(monkeypatch, tmp_path, capsys):
    assert _import_text(monkeypatch, tmp_path, _period_toc(3) + _em_body(1, 3)) == 3
    before = {f.name: f.read_text() for f in _written(tmp_path)}
    capsys.readouterr()
    lines = _period_toc(4) + _em_body(1, 4)
    assert _import_text(monkeypatch, tmp_path, lines, dry_run=True) == 4
    assert {f.name: f.read_text() for f in _written(tmp_path)} == before  # nothing written or deleted
    out = capsys.readouterr().out
    assert "TOC numbers: 4, imported: 4, missing: none" in out
    for k in (1, 2, 3, 4):
        assert f"Heading{k}" in out
    assert _real("S1")[:60] in out and _real("S1")[:61] not in out
    assert str(len(_real("S1"))) in out


def test_dry_run_still_runs_every_check(monkeypatch, tmp_path, capsys):
    with pytest.raises(ValueError, match=r"missing: 1\b"):
        _import_text(monkeypatch, tmp_path, _period_toc(5) + WRAPPED_S1 + _em_body(2, 5), dry_run=True)
    assert not (tmp_path / "o").exists()
    assert "TOC numbers: 5, imported: 4, missing: 1" in capsys.readouterr().out


def test_cli_dry_run_and_allow_missing(tmp_path, capsys):
    path = _write(tmp_path, [_period_toc(5) + _body_lines(5)[1:]], "absent_s1.pdf")
    base = ["--key", "it-act-2025", "--pdf", str(path), "--source-url", "u", "--data-dir", str(tmp_path)]
    target = tmp_path / "india" / "pdf" / "it-act-2025"
    assert main(base) == 1
    assert "missing: 1" in capsys.readouterr().err
    assert main([*base, "--dry-run", "--allow-missing", "1"]) == 0
    out = capsys.readouterr().out
    assert "TOC numbers: 5, imported: 4, missing: none" in out and "Heading2" in out
    assert not target.exists()
    assert main([*base, "--allow-missing", " 1 ,9Z"]) == 0
    assert len(list(target.glob("*.json"))) == 4


# ---- Fix round 5: lowest-number check, allow_missing type, full dry-run lists ----

_DIGIT_WORDS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


def _name(k):
    """A heading unique per number even with digits ignored (running-header keys drop digits)."""
    return "Provision " + "".join(_DIGIT_WORDS[int(d)] for d in str(k))


def _toc_page(heading, numbers):
    return [*heading, *[f"{k}. {_name(k)}." for k in numbers]]


def _paged(pages):
    return ["\f".join("\n".join(page) for page in pages)]


def _named_body(start, end):
    return [f"{k}. {_name(k)}.—{_real('S' + str(k))}" for k in range(start, end + 1)]


def _toc_continued_layout(first_heading, running_heading, n, first_page):
    """TOC page 1 under `first_heading`, the rest of the TOC on pages headed `running_heading`."""
    pages = [_toc_page(["THE IMAGINARY ACT, 2099", *first_heading], range(1, first_page + 1))]
    for start in range(first_page + 1, n + 1, 10):
        pages.append(_toc_page([running_heading], range(start, min(start + 10, n + 1))))
    return _paged([*pages, _named_body(1, n)])


@pytest.mark.parametrize("first_heading, running_heading, n, first_page, missing", [
    (["TABLE OF CONTENTS"], "Contents", 40, 3, "1, 2, 3"),
    (["ARRANGEMENT OF", "SECTIONS"], "ARRANGEMENT OF SECTIONS", 200, 10, "1, 2, 3, 4, 5, 6, 7, 8, 9, 10"),
], ids=["table-of-contents-then-running-contents", "split-heading-200-sections"])
def test_toc_heading_recognised_only_from_page_two_is_refused(
    monkeypatch, tmp_path, first_heading, running_heading, n, first_page, missing
):
    """Body s1..sK are consumed as TOC, so the TOC's numbers read K+1..N, 1..K."""
    lines = _toc_continued_layout(first_heading, running_heading, n, first_page)
    with pytest.raises(ValueError, match=rf"missing: {missing};.*first imported section is "
                                         rf"{first_page + 1}, lowest section number in the TOC is 1"):
        _import_text(monkeypatch, tmp_path, lines)
    assert not _written(tmp_path)


def test_toc_heading_recognised_on_page_one_and_repeated_imports_every_section(monkeypatch, tmp_path):
    lines = _toc_continued_layout(["CONTENTS"], "Contents", 40, 3)
    assert _import_text(monkeypatch, tmp_path, lines) == 40


def test_allow_missing_rejects_a_plain_string(monkeypatch, tmp_path):
    lines = _period_toc(5) + _em_body(3, 5)
    with pytest.raises(TypeError, match="allow_missing"):
        _import_text(monkeypatch, tmp_path, lines, allow_missing="12")
    assert not _written(tmp_path)


def test_dry_run_lists_every_missing_number_and_the_error_points_to_it(monkeypatch, tmp_path, capsys):
    lines = _toc_page(["ARRANGEMENT OF SECTIONS"], range(1, 41)) + _named_body(1, 1)
    with pytest.raises(ValueError) as exc:
        _import_text(monkeypatch, tmp_path, lines, dry_run=True)
    out = capsys.readouterr().out
    assert "missing: " + ", ".join(str(k) for k in range(2, 41)) + "\n" in out
    shown = ", ".join(str(k) for k in range(2, 32))
    assert f"missing: {shown} (9 more — run --dry-run for the full list)" in str(exc.value)
    suggested = ",".join(str(k) for k in range(2, 32))
    assert f"--allow-missing {suggested} and the 9 more that --dry-run lists" in str(exc.value)


def test_dry_run_prints_discarded_toc_and_imported_body_characters(monkeypatch, tmp_path, capsys):
    toc = _period_toc(3)
    discarded = sum(len(line) for line in toc)
    body = sum(len(_real(f"S{k}")) for k in (1, 2, 3))
    assert _import_text(monkeypatch, tmp_path, toc + _em_body(1, 3), dry_run=True) == 3
    assert f"TOC text discarded: {discarded} chars; imported body text: {body} chars" in capsys.readouterr().out
    assert _import_text(monkeypatch, tmp_path, _em_body(1, 3), dry_run=True) == 3
    assert f"TOC text discarded: 0 chars; imported body text: {body} chars" in capsys.readouterr().out
