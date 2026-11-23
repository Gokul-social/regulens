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
_ARRANGEMENT = re.compile(
    r"^\s*(?:ARRANGEMENT\s+OF\s+(?:SECTIONS|RULES|REGULATIONS)|CONTENTS)\s*$", re.IGNORECASE
)
# Any numbered line (period- or dash-ending); used to record what the TOC lists.
_TOC_NUMBER = re.compile(r"^\s*(\d{1,3}(?:-?[A-Z]{1,5})?)\.\s+(\S.*)$")
_TOC_BODY_CHARS = 25  # a repeated number with a body this long is not a TOC echo
_REAL_BODY_CHARS = 120  # a section body this long is real law text, not a TOC entry
_EMPTY_BODY_CHARS = 40  # bodies shorter than this count as empty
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
    appears in such positions on 3+ pages. Body lines are never dropped."""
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
        kept += [ln for i, ln in enumerate(lines) if not (i in edges and _line_key(ln) in running)]
    return "\n".join(kept)


def split_sections(text: str) -> list[tuple[str, str, str]]:
    """Cut `text` into `(section_number, heading, body)` in document order,
    after removing running headers and footers.

    A table of contents (a line that is just "ARRANGEMENT OF SECTIONS/RULES/
    REGULATIONS" or "CONTENTS") is skipped. Every numbered TOC line (period- or
    dash-ending) is recorded; TOC mode ends when a recorded number reappears as
    a section heading (the body restarts), or when a TOC entry's text reaches
    120 characters (it is then real text and is kept). Entries discarded as TOC
    are logged at WARNING; a TOC that never ends raises ValueError.
    Everything from the first ALL-UPPERCASE Schedule heading on is dropped
    (logged at WARNING) -- but never before a section with a real body
    (>= 120 characters) has been seen after the TOC."""
    return _split(text)[0]


def _is_schedule_heading(line: str) -> bool:
    return not any(c.islower() for c in line) and _SCHEDULE.match(line) is not None


def _split(text: str) -> tuple[list[tuple[str, str, str]], bool]:
    """`split_sections` plus whether a table of contents was seen."""
    sections: list[list] = []  # [number, heading, body, from_toc]
    in_toc = False
    toc_seen = False
    toc_numbers: set[str] = set()
    lines = _strip_running_lines(text).splitlines()
    for i, line in enumerate(lines):
        if _ARRANGEMENT.match(line):
            in_toc = toc_seen = True
            continue
        if _is_schedule_heading(line):
            has_body = any(len(s[2]) >= _REAL_BODY_CHARS for s in sections)
            if in_toc and not has_body:
                continue  # Schedules listed in the TOC
            if has_body or not toc_seen:
                dropped = sum(len(rest) for rest in lines[i:])
                logger.warning(
                    "Schedule cut at line %d %r: dropped %d characters", i + 1, line.strip(), dropped
                )
                break
            logger.warning(
                "Schedule heading at line %d %r NOT cut: no section with a real body "
                "(>= %d chars) seen after the table of contents yet",
                i + 1, line.strip(), _REAL_BODY_CHARS,
            )
        m = _SECTION_START.match(line)
        t = _TOC_NUMBER.match(line) if in_toc else None
        if m:
            num = m.group(1).lower()
            if in_toc and num in toc_numbers:
                in_toc = False  # the body restarts at an already-listed number
            if in_toc:
                toc_numbers.add(num)
            sections.append([m.group(1), m.group(2).strip(), line[m.end():].strip(), in_toc])
        elif t:
            toc_numbers.add(t.group(1).lower())
            sections.append([t.group(1), t.group(2).strip(), "", True])
            continue
        elif sections and line.strip():
            sections[-1][2] += "\n" + line.strip()
        if sections and sections[-1][3] and len(sections[-1][2]) >= _REAL_BODY_CHARS:
            sections[-1][3] = False  # real text, not a TOC entry: keep it
            in_toc = False
    if in_toc:
        raise ValueError(
            "table of contents detected but the body never started — check the PDF layout"
        )
    discarded = [s[0] for s in sections if s[3]]
    if discarded:
        logger.warning(
            "Table of contents entries discarded (body < %d chars): %s",
            _REAL_BODY_CHARS, ", ".join(discarded),
        )
    found = [(num, heading, body.strip()) for num, heading, body, from_toc in sections if not from_toc]
    return _resolve_repeats(found), toc_seen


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


def import_pdf(entry: ManifestEntry, pdf_path: Path, out_dir: Path, *, source_url: str) -> int:
    """Write LegalDocument JSON to `out_dir/pdf/<key>/`; returns how many.

    Acts and rules are split into one document per section; notifications,
    circulars and GOs are imported whole as a single document."""
    text = extract_text(pdf_path)
    target = Path(out_dir) / "pdf" / entry.key
    if entry.doc_type in _WHOLE_DOCUMENT_TYPES:
        docs = [_import_whole_document(entry, text, source_url)]
    else:
        sections, toc_seen = _split(text)
        if not sections:
            raise ValueError(f"{pdf_path}: no numbered sections found; nothing to import")
        numbers = [num.lower() for num, _, _ in sections]
        dupes = sorted({n for n in numbers if numbers.count(n) > 1})
        if dupes:
            raise ValueError(f"{pdf_path}: duplicate section number(s): {', '.join(dupes)}")
        empty = sum(len(body) < _EMPTY_BODY_CHARS for _, _, body in sections)
        if toc_seen and empty * 2 > len(sections):
            raise ValueError(
                f"{pdf_path}: {empty} of {len(sections)} sections have an empty body; "
                "the table of contents was probably mistaken for the text"
            )
        docs = [build_section_document(entry, n, h, b, source_url) for n, h, b in sections]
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
    try:
        count = import_pdf(entry, args.pdf, args.data_dir / "india", source_url=args.source_url)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    logger.info("%s: wrote %d section files", entry.key, count)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
