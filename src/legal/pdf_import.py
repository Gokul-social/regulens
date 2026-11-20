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

from src.legal.manifest import ManifestEntry, build_section_document, load_manifest

logger = logging.getLogger(__name__)

PAGE_BREAK = "\f"
MIN_TEXT_CHARS = 200
HEADER_MIN_PAGES = 3
_SECTION_START = re.compile(r"^\s*(\d{1,3}[A-Z]{0,2})\.\s+(.{3,120}?)[.—–-]")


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
    after removing running headers and footers."""
    sections: list[list[str]] = []
    for line in _strip_running_lines(text).splitlines():
        m = _SECTION_START.match(line)
        if m:
            rest = line[m.end():].strip()
            sections.append([m.group(1), m.group(2).strip(), rest])
        elif sections and line.strip():
            sections[-1][2] += "\n" + line.strip()
    return [(num, heading, body.strip()) for num, heading, body in sections]


def import_pdf(entry: ManifestEntry, pdf_path: Path, out_dir: Path, *, source_url: str) -> int:
    """Write one LegalDocument JSON per section to `out_dir/pdf/<key>/`;
    returns how many."""
    sections = split_sections(extract_text(pdf_path))
    if not sections:
        raise ValueError(f"{pdf_path}: no numbered sections found; nothing to import")
    numbers = [num.lower() for num, _, _ in sections]
    dupes = sorted({n for n in numbers if numbers.count(n) > 1})
    if dupes:
        raise ValueError(f"{pdf_path}: duplicate section number(s): {', '.join(dupes)}")
    target = Path(out_dir) / "pdf" / entry.key
    target.mkdir(parents=True, exist_ok=True)
    for stale in target.glob("s*.json"):
        stale.unlink()
    for index, (num, heading, body) in enumerate(sections, start=1):
        doc = build_section_document(entry, num, heading, body, source_url)
        (target / f"s{index:04d}.json").write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    return len(sections)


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
