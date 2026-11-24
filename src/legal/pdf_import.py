"""Import laws that are not on India Code from an official PDF.

`extract_text` pulls the text layer, `split_sections` cuts it at numbered
section headings, and `import_pdf` writes one `LegalDocument` JSON per section
(same doc_id/title convention as the India Code importer).
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError

from src.legal.document import LegalDocument
from src.legal.manifest import ManifestEntry, build_section_document, load_manifest

logger = logging.getLogger(__name__)

PAGE_BREAK = "\f"
MIN_TEXT_CHARS = 200
HEADER_MIN_PAGES = 3
# Number like 2, 2A, 80JJAA, 115BAC, 80-IA. The heading ends at ".—", ".–",
# ".-" or a standalone dash; a plain hyphen inside a word ("income-tax") does not.
_SECTION_START = re.compile(r"^\s*(\d{1,3}(?:-?[A-Z]{1,5})?)\.\s+(.{3,120}?)(?:\.\s?[—–-]|\s?[—–])")
# A schedule heading is an ALL-UPPERCASE line ("THE THIRD SCHEDULE", "SCHEDULE II");
# prose such as "the Third Schedule." must never cut the Act.
_SCHEDULE = re.compile(
    r"^\s*(?:THE\s+(?:(?:FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH"
    r"|ELEVENTH|TWELFTH|THIRTEENTH|FOURTEENTH)\s+)?SCHEDULE|SCHEDULE\s+[IVXLC]+)\b.{0,60}$"
)
# Whole stripped line only. Rules PDFs say "ARRANGEMENT OF RULES" or just "CONTENTS".
_TOC_HEADING = re.compile(
    r"^\s*(?:ARRANGEMENT\s+OF\s+(?:SECTIONS|RULES|REGULATIONS)|CONTENTS)\s*$", re.IGNORECASE
)
# After section text this form is refused; a bare "Contents" there stays ordinary text.
_ARRANGEMENT_HEADING = re.compile(r"^\s*ARRANGEMENT\s+OF\s+(?:SECTIONS|RULES|REGULATIONS)\s*$", re.IGNORECASE)
# Any numbered line (period- or dash-ending); used to record what the TOC lists.
_TOC_NUMBER = re.compile(r"^\s*(\d{1,3}(?:-?[A-Z]{1,5})?)\.\s+(\S.*)$")
_TOC_BODY_CHARS = 25  # a repeated number with a body this long is not a TOC echo
_EMPTY_BODY_CHARS = 40  # bodies shorter than this count as empty
_TOC_MIN_COVERAGE_PCT = 90  # share of the TOC's section numbers that must be imported
_LIST_LIMIT = 30  # how many numbers an error or log line lists
_WHOLE_DOCUMENT_TYPES = ("notification", "circular", "go")


def extract_text(pdf_path: Path) -> str:
    """Text of every page joined by a form feed. Raises ValueError for a PDF
    with no usable text layer (a scan)."""
    try:
        reader = PdfReader(str(pdf_path))
        pages = [page.extract_text() or "" for page in reader.pages]
    except PyPdfError as exc:
        raise ValueError(f"{pdf_path}: not a readable PDF ({exc})") from exc
    if sum(len(p.strip()) for p in pages) < MIN_TEXT_CHARS:
        raise ValueError("no extractable text — scanned PDF; OCR is not supported yet")
    return PAGE_BREAK.join(pages)


def _line_key(line: str) -> str:
    return re.sub(r"[\d\s]+", "", line)


def _edge_indexes(lines: list[str]) -> set[int]:
    """Indexes of the first 2 and last 2 non-empty lines of a page."""
    idx = [i for i, line in enumerate(lines) if line.strip()]
    return set(idx[:2]) | set(idx[-2:])


def _is_header_candidate(key: str) -> bool:
    return sum(c.isalpha() for c in key) >= 4


def _strip_running_lines(text: str) -> str:
    """Drop running headers/footers: lines in the first 2 or last 2 non-empty
    positions of a page whose key (digits/spaces ignored) has 4+ letters and
    appears in such positions on 3+ pages. Body lines are never dropped, nor is a
    table-of-contents heading (it may repeat at the top of every TOC page)."""
    pages = [p.splitlines() for p in text.split(PAGE_BREAK)]
    page_count: dict[str, int] = {}
    for lines in pages:
        keys = {_line_key(lines[i]) for i in _edge_indexes(lines)}
        for key in filter(_is_header_candidate, keys):
            page_count[key] = page_count.get(key, 0) + 1
    running = {k for k, n in page_count.items() if n >= HEADER_MIN_PAGES}
    kept: list[str] = []
    for lines in pages:
        edges = _edge_indexes(lines)
        kept += [
            ln for i, ln in enumerate(lines)
            if not (i in edges and _line_key(ln) in running and not _TOC_HEADING.match(ln))
        ]
    return "\n".join(kept)


def split_sections(text: str) -> list[tuple[str, str, str]]:
    """Cut `text` into `(section_number, heading, body)` in document order,
    after removing running headers and footers.

    One rule for tables of contents: a heading line that is just "ARRANGEMENT OF
    SECTIONS/RULES/REGULATIONS" or "CONTENTS" (recognised only before any
    section has been parsed) starts TOC mode. In TOC mode every numbered line
    (period- or dash-ending) only records its number; every other line (wrapped
    headings, CHAPTER titles, long title, preamble) and every Schedule heading
    is discarded. The body starts at the first section heading whose number was
    already recorded. A TOC with no such repeat raises ValueError, and so does an
    "ARRANGEMENT OF ..." heading after section text (a cover page with numbered
    lines); a bare "Contents" there is ordinary text.
    Outside TOC mode, the first ALL-UPPERCASE Schedule heading cuts the rest of
    the text (logged at WARNING with line, text and characters dropped).

    This function does not prove the split is complete; `import_pdf` checks the
    result against the TOC (see `_check_sections`) and `--dry-run` shows it.
    Known limitation: if the TOC's own numbers are not recorded (an unusual TOC
    format), the body is consumed as TOC and a later numbered list (Schedule
    paragraphs) becomes the "body"; the checks refuse this unless that list
    covers the recorded numbers, so the dry-run table is the final safeguard."""
    return _split(text).sections


def _is_schedule_heading(line: str) -> bool:
    return not any(c.islower() for c in line) and _SCHEDULE.match(line) is not None


def _list_preview(items: list[str]) -> str:
    if not items:
        return "none"
    more = len(items) - _LIST_LIMIT
    return ", ".join(items[:_LIST_LIMIT]) + (f", ... (+{more} more)" if more > 0 else "")


@dataclass
class _Split:
    sections: list[tuple[str, str, str]]
    toc_seen: bool = False
    # numbers recorded in TOC mode, as printed, first occurrence order
    toc_numbers: list[str] = field(default_factory=list)
    # (number, line number, line) of numbered lines dropped before the first section
    preamble_numbers: list[tuple[str, int, str]] = field(default_factory=list)
    toc_chars: int = 0  # characters of table-of-contents text discarded


def _split(text: str) -> _Split:
    """`split_sections` plus what the checks in `import_pdf` need."""
    sections: list[list[str]] = []  # [number, heading, body]
    in_toc = toc_seen = False
    toc_numbers: dict[str, str] = {}  # lower-case number -> number as printed
    toc_chars = 0
    preamble: list[tuple[str, int, str]] = []
    lines = _strip_running_lines(text).splitlines()
    for i, line in enumerate(lines):
        if not in_toc and _TOC_HEADING.match(line):
            if not sections:
                in_toc = toc_seen = True
                toc_chars += len(line.strip())
                continue
            if _ARRANGEMENT_HEADING.match(line):
                raise ValueError(
                    "table of contents heading found after section text — cover pages with "
                    "numbered lines are not supported; trim the PDF"
                )
        m = _SECTION_START.match(line)
        if in_toc:
            if m and m.group(1).lower() in toc_numbers:
                in_toc = False  # the body restarts at an already-listed number
            else:
                t = _TOC_NUMBER.match(line)
                if t:
                    toc_numbers.setdefault(t.group(1).lower(), t.group(1))
                toc_chars += len(line.strip())
                continue  # everything else in the TOC is discarded
        if _is_schedule_heading(line):
            dropped = sum(len(rest) for rest in lines[i:])
            logger.warning(
                "Schedule cut at line %d %r: dropped %d characters", i + 1, line.strip(), dropped
            )
            break
        if m:
            sections.append([m.group(1), m.group(2).strip(), line[m.end():].strip()])
        elif sections:
            if line.strip():
                sections[-1][2] += "\n" + line.strip()
        elif t := _TOC_NUMBER.match(line):
            preamble.append((t.group(1), i + 1, line.strip()))
    if in_toc:
        raise ValueError(
            "table of contents detected but the body never started — check the PDF layout"
        )
    recorded = list(toc_numbers.values())
    if toc_seen:
        logger.warning(
            "Table of contents skipped: %d section numbers recorded (%s), "
            "%d characters of table-of-contents text discarded",
            len(recorded), _list_preview(recorded), toc_chars,
        )
    found = [(num, heading, body.strip()) for num, heading, body in sections]
    return _Split(_resolve_repeats(found), toc_seen, recorded, preamble, toc_chars)


def _resolve_repeats(sections: list[tuple[str, str, str]]) -> list[tuple[str, str, str]]:
    """Drop table-of-contents echoes: for a repeated number, discard the
    occurrences with a near-empty body when another one has a real body. Two
    real bodies for one number are kept so the caller can report them."""
    real = {
        num.lower() for num, _, body in sections if len(body) >= _TOC_BODY_CHARS
    }
    return [
        (num, heading, body)
        for num, heading, body in sections
        if len(body) >= _TOC_BODY_CHARS or num.lower() not in real
    ]


def _write_document(target: Path, index: int, doc: LegalDocument) -> None:
    (target / f"s{index:04d}.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")


def _import_whole_document(entry: ManifestEntry, text: str, source_url: str) -> LegalDocument:
    title = entry.short_title + (f", {entry.notification_no}" if entry.notification_no else "")
    return LegalDocument(
        doc_id=entry.key,
        title=title,
        text=_strip_running_lines(text).strip(),
        source_url=source_url,
        issuer=entry.issuer,
        doc_type=entry.doc_type,
        notification_no=entry.notification_no,
        effective_from=entry.effective_from,
        effective_to=entry.effective_to,
        jurisdiction=entry.jurisdiction,
        status=entry.status,
        confidence=entry.confidence,
    )


@dataclass
class _Coverage:
    expected: list[str]  # TOC numbers minus the allowed-missing ones
    missing: list[str]  # expected but not imported
    extra: list[str]  # imported but not in the TOC
    line: str  # one-line summary for the log and the error (lists cut after _LIST_LIMIT)
    full_line: str  # the same with every number listed, for the dry run


def _coverage_list(items: list[str], limit: int | None) -> str:
    if not items:
        return "none"
    if limit is None or len(items) <= limit:
        return ", ".join(items)
    return f"{', '.join(items[:limit])} ({len(items) - limit} more — run --dry-run for the full list)"


def _toc_coverage(split: _Split, allowed: set[str]) -> _Coverage:
    imported = [num for num, _, _ in split.sections]
    got = {num.lower() for num in imported}
    listed = {num.lower() for num in split.toc_numbers}
    expected = [num for num in split.toc_numbers if num.lower() not in allowed]
    missing = [num for num in expected if num.lower() not in got]
    extra = [num for num in imported if num.lower() not in listed]
    excused = [num for num in split.toc_numbers if num.lower() in allowed]

    def line(limit: int | None) -> str:
        text = (
            f"TOC numbers: {len(split.toc_numbers)}, imported: {len(imported)}, "
            f"missing: {_coverage_list(missing, limit)}"
        )
        if excused:
            text += f", allowed missing: {_coverage_list(excused, limit)}"
        if extra:
            text += f", not in TOC: {_coverage_list(extra, limit)}"
        return text

    return _Coverage(expected, missing, extra, line(_LIST_LIMIT), line(None))


def _number_key(num: str) -> tuple[int, str]:
    """Sort key for a section number: numeric part, then suffix (2 < 2A < 10 < 80-IA)."""
    digits = re.match(r"\d+", num).group()
    return int(digits), num[len(digits):].lstrip("-").lower()


def _check_coverage(pdf_path: Path, imported: list[str], coverage: _Coverage) -> None:
    """With a TOC: the first imported number must be the TOC's lowest number, and
    at least 90% of the TOC's numbers must be imported (allowed-missing excluded).
    The lowest, not the first listed: when TOC mode starts late, the body's first
    sections are read as TOC and their numbers are recorded after the rest."""
    expected, missing = coverage.expected, coverage.missing
    if not expected:
        return
    lowest = min(expected, key=_number_key)
    found = len(expected) - len(missing)
    if imported[0].lower() == lowest.lower() and found * 100 >= _TOC_MIN_COVERAGE_PCT * len(expected):
        if missing or coverage.extra:
            logger.warning("Table of contents coverage: %s", coverage.line)
        else:
            logger.info("Table of contents coverage: %s", coverage.line)
        return
    if missing:
        more = len(missing) - _LIST_LIMIT
        rest = f" and the {more} more that --dry-run lists" if more > 0 else ""
        proceed = (
            f"if they are genuinely absent from the PDF, re-run with --allow-missing "
            f"{','.join(missing[:_LIST_LIMIT])}{rest}"
        )
    else:
        proceed = "check the PDF layout"
    raise ValueError(
        f"{pdf_path}: sections listed in the table of contents were not imported ({coverage.line}; "
        f"first imported section is {imported[0]}, lowest section number in the TOC is {lowest}). "
        f"Run with --dry-run and compare the table against the PDF; {proceed}"
    )


def _check_preamble(pdf_path: Path, split: _Split, imported: list[str], allowed: set[str]) -> None:
    """Without a TOC: a numbered line dropped before the first section must be an
    imported section number (else its text was lost, e.g. a wrapped heading)."""
    got = {num.lower() for num in imported} | allowed
    lost = [(num, no, text) for num, no, text in split.preamble_numbers if num.lower() not in got]
    if not lost:
        return
    numbers = list(dict.fromkeys(num for num, _, _ in lost))
    _, line_no, text = lost[0]
    raise ValueError(
        f"{pdf_path}: numbered line(s) before the first section were not imported: "
        f"{_list_preview(numbers)} (line {line_no}: {text!r}); a section heading may wrap onto "
        "the next line. Run with --dry-run and compare the table against the PDF; if these are "
        f"not sections of the law, re-run with --allow-missing {','.join(numbers[:_LIST_LIMIT])}"
    )


def _check_sections(pdf_path: Path, split: _Split, allowed: set[str], coverage: _Coverage | None) -> None:
    """Refuse (ValueError) a split that is likely to be missing or wrong law text."""
    sections = split.sections
    if not sections:
        raise ValueError(f"{pdf_path}: no numbered sections found; nothing to import")
    numbers = [num.lower() for num, _, _ in sections]
    dupes = sorted({n for n in numbers if numbers.count(n) > 1})
    if dupes:
        raise ValueError(f"{pdf_path}: duplicate section number(s): {', '.join(dupes)}")
    imported = [num for num, _, _ in sections]
    if coverage is not None:
        _check_coverage(pdf_path, imported, coverage)
    else:
        _check_preamble(pdf_path, split, imported, allowed)
    empty = sum(len(body) < _EMPTY_BODY_CHARS for _, _, body in sections)
    if split.toc_seen and empty * 2 > len(sections):
        raise ValueError(
            f"{pdf_path}: {empty} of {len(sections)} sections have an empty body; "
            "the table of contents was probably mistaken for the text"
        )
    wordless = sum(not any(c.isalpha() for c in body) for _, _, body in sections)
    if wordless * 2 > len(sections):
        raise ValueError(
            f"{pdf_path}: {wordless} of {len(sections)} sections have no text; a table of contents "
            "was probably mistaken for the text (its heading must be a line of its own: "
            "ARRANGEMENT OF SECTIONS/RULES/REGULATIONS or CONTENTS)"
        )


def _clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 3] + "..."


def _print_summary(rows: list[tuple[str, str, str]], *summary_lines: str) -> None:
    """Dry-run table: number, heading, body length, first 60 characters of body;
    then the summary lines."""
    print(f"{'No.':<8} {'Heading':<40} {'Chars':>6}  Body (first 60 characters)")
    for num, heading, body in rows:
        print(f"{num:<8} {_clip(heading, 40):<40} {len(body):>6}  {' '.join(body.split())[:60]}")
    for line in summary_lines:
        print(line)


def import_pdf(
    entry: ManifestEntry,
    pdf_path: Path,
    out_dir: Path,
    *,
    source_url: str,
    allow_missing: Collection[str] = frozenset(),
    dry_run: bool = False,
) -> int:
    """Write LegalDocument JSON to `out_dir/pdf/<key>/`; returns how many.

    Acts and rules are split into one document per section; notifications,
    circulars and GOs are imported whole as a single document.
    `allow_missing`: section numbers the operator confirmed are absent from the
    PDF; they are excused from the TOC coverage and numbered-preamble checks. A
    plain str is refused (TypeError): it would be read character by character.
    `dry_run`: split and run every check, print a per-section table, the TOC
    coverage line (every missing number) and how many characters of TOC text were
    discarded and of body text imported (a Schedule imported as the Act shows up
    as a large TOC count), write nothing, and return the count that would be written."""
    if isinstance(allow_missing, str):
        raise TypeError("allow_missing must be a collection of section numbers, not a str")
    text = extract_text(pdf_path)
    if entry.doc_type in _WHOLE_DOCUMENT_TYPES:
        docs = [_import_whole_document(entry, text, source_url)]
        if dry_run:
            _print_summary([(entry.key, docs[0].title, docs[0].text)], "TOC: not checked (whole document)")
    else:
        split = _split(text)
        allowed = {num.strip().lower() for num in allow_missing}
        coverage = _toc_coverage(split, allowed) if split.toc_seen else None
        if dry_run:
            body_chars = sum(len(body) for _, _, body in split.sections)
            _print_summary(
                split.sections,
                coverage.full_line if coverage else "TOC: none detected",
                f"TOC text discarded: {split.toc_chars} chars; imported body text: {body_chars} chars",
            )
        _check_sections(pdf_path, split, allowed, coverage)
        docs = [build_section_document(entry, n, h, b, source_url) for n, h, b in split.sections]
    if dry_run:
        return len(docs)
    target = Path(out_dir) / "pdf" / entry.key
    target.mkdir(parents=True, exist_ok=True)
    for stale in target.glob("s*.json"):
        stale.unlink()
    for index, doc in enumerate(docs, start=1):
        _write_document(target, index, doc)
    return len(docs)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Import a law from an official PDF.")
    parser.add_argument("--key", required=True, help="manifest key (source must be pdf)")
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--source-url", required=True, help="official URL of the PDF")
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument(
        "--allow-missing", default="", metavar="NUMBERS",
        help="comma-separated section numbers you confirmed are absent from the PDF, e.g. 4,5A,12",
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="split and run every check, print a per-section table, write nothing",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    entry = next((e for e in load_manifest() if e.key == args.key), None)
    if entry is None:
        print(f"error: unknown manifest key {args.key!r}", file=sys.stderr)
        return 1
    if entry.source != "pdf":
        print(f"error: {args.key!r} has source={entry.source!r}, not 'pdf'", file=sys.stderr)
        return 1
    if not args.pdf.is_file():
        print(f"error: PDF not found: {args.pdf}", file=sys.stderr)
        return 1
    allow_missing = {num.strip() for num in args.allow_missing.split(",") if num.strip()}
    try:
        count = import_pdf(
            entry, args.pdf, args.data_dir / "india", source_url=args.source_url,
            allow_missing=allow_missing, dry_run=args.dry_run,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        logger.info("%s: dry run, %d section files would be written; nothing written", entry.key, count)
    else:
        logger.info("%s: wrote %d section files", entry.key, count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
