#!/usr/bin/env python3
"""eCFR Title 12 scraper for ReguLens.

Downloads Title 12 (Banks and Banking) of the Code of Federal Regulations from
the official eCFR versioner API, parses the XML and writes one JSON file per
CFR part to data/ecfr/title-12/<date>/, with one record per section/appendix.

CFPB regulations are Chapter X (parts 1000-1099), e.g. Reg B = part 1002,
Reg E = 1005, Reg Z = 1026.

Usage:
    python scrapers/ecfr_scraper.py                    # all of Title 12, latest date
    python scrapers/ecfr_scraper.py --chapter X        # CFPB regulations only
    python scrapers/ecfr_scraper.py --part 1026 --date 2025-01-01
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import requests
from lxml import etree

log = logging.getLogger("ecfr")

TITLE = 12
API_BASE = "https://www.ecfr.gov/api/versioner/v1"
FULL_URL = API_BASE + "/full/{date}/title-{title}.xml"
TITLES_URL = API_BASE + "/titles.json"
SITE_BASE = "https://www.ecfr.gov"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
USER_AGENT = "ReguLens/1.0 (regulatory text ingestion)"

# eCFR hierarchy: DIV1 title > DIV3 chapter > DIV4 subchapter > DIV5 part >
# DIV6 subpart > DIV7 subject group > DIV8 section; DIV9 = appendix.
RECORD_TAGS = ("DIV8", "DIV9")
TABLE_TAGS = {"TABLE", "GPOTABLE"}
SKIP_TAGS = {"HEAD", "CITA", "PRTPAGE", "img", "IMG"}
BLOCK_TAGS = {
    "P", "FP", "HD1", "HD2", "HD3", "HD4", "HED", "PSPACE", "EXTRACT", "NOTE",
    "NOTES", "EXAMPLE", "FTNT", "EDNOTE", "EFFDNOT", "DIV", "SECAUTH", "APPRO",
    "TABLE", "GPOTABLE",
}


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def element_text(el) -> str:
    # itertext() drops <br/>, which would glue "count<br/>(A)" into "count(A)".
    for br in el.iter("br", "BR"):
        br.tail = " " + (br.tail or "")
    return clean("".join(el.itertext()))


def table_text(el) -> str:
    """Render HTML-style (TR/TD) and GPO-style (ROW/ENT) tables one row per line."""
    lines = []
    for row in el.iter("TR", "ROW", "BOXHD"):
        cells = [element_text(c) for c in row if c.tag in ("TD", "TH", "ENT", "CHED")]
        cells = [c for c in cells if c]
        if cells:
            lines.append(" | ".join(cells))
    caption = el.find(".//CAPTION")
    if caption is None:
        caption = el.find(".//TTITLE")
    if caption is not None and element_text(caption):
        lines.insert(0, element_text(caption))
    return "\n".join(lines)


def block_texts(el):
    """Yield one string per paragraph-level block under `el`, in document order."""
    for child in el:
        if not isinstance(child.tag, str) or child.tag in SKIP_TAGS:
            continue
        if child.tag in TABLE_TAGS:
            text = table_text(child)
        elif any(isinstance(gc.tag, str) and gc.tag in BLOCK_TAGS for gc in child):
            yield from block_texts(child)
            continue
        else:
            text = element_text(child)
        if text:
            yield text


def head_of(el) -> str | None:
    head = el.find("HEAD")
    return element_text(head) if head is not None else None


def hierarchy(el) -> dict:
    """Parse the hierarchy_metadata attribute ({"path": ..., "citation": ...}).

    Part/subpart attributes are double-escaped in the source XML, so unescape
    until it's valid JSON.
    """
    raw = el.get("hierarchy_metadata")
    if not raw:
        return {}
    for _ in range(3):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            raw = html.unescape(raw)
    return {}


def fallback_hierarchy(el, part_n: str | None) -> dict:
    """Deterministically reconstruct what hierarchy_metadata would have
    given, for the (confirmed) case where eCFR's API omits that attribute
    entirely on a full-title (unfiltered) fetch -- it's present when the
    fetch is scoped with ?part= or ?chapter=, so this is a fallback, not
    a replacement; hierarchy() is tried first.
    """
    n = el.get("N") or ""
    tag = el.tag
    if tag == "DIV5":  # PART
        return {"path": f"/on/_SUBSTITUTE_DATE_/title-{TITLE}/part-{n}", "citation": f"{TITLE} CFR Part {n}"}
    if tag == "DIV6":  # SUBPART
        return {
            "path": f"/on/_SUBSTITUTE_DATE_/title-{TITLE}/part-{part_n}/subpart-{n}",
            "citation": f"{TITLE} CFR Part {part_n} Subpart {n}",
        }
    if tag == "DIV8":  # SECTION
        return {"path": f"/on/_SUBSTITUTE_DATE_/title-{TITLE}/section-{n}", "citation": f"{TITLE} CFR {n}"}
    if tag == "DIV9":  # APPENDIX
        return {
            "path": f"/on/_SUBSTITUTE_DATE_/title-{TITLE}/part-{part_n}/appendix-{n}",
            "citation": f"{n}, Title {TITLE}",
        }
    return {}


def ecfr_url(meta: dict, date: str) -> str | None:
    path = meta.get("path")
    return SITE_BASE + quote(path.replace("_SUBSTITUTE_DATE_", date)) if path else None


def ancestor(el, div_type: str, stop=None):
    node = el.getparent()
    while node is not None and node is not stop:
        if node.get("TYPE") == div_type:
            return node
        node = node.getparent()
    return None


def label(el) -> dict | None:
    if el is None:
        return None
    return {"id": el.get("N"), "heading": head_of(el)}


def part_notes(part, tag: str) -> str | None:
    node = part.find(tag)
    if node is None:
        return None
    return clean(" ".join(t for t in block_texts(node))) or element_text(node) or None


def parse_part(part, date: str) -> dict:
    """Turn one DIV5 PART element into a JSON-ready record."""
    part_meta = hierarchy(part) or fallback_hierarchy(part, part.get("N"))
    chapter = ancestor(part, "CHAPTER")
    subchapter = ancestor(part, "SUBCHAP")

    sections = []
    for el in part.iter(*RECORD_TAGS):
        meta = hierarchy(el) or fallback_hierarchy(el, part.get("N"))
        cita = el.find("CITA")
        text = "\n".join(block_texts(el))
        heading = head_of(el)
        if not text and "[reserved]" in (heading or "").lower():
            continue
        # Some appendices are scanned forms with no text; keep a pointer to them.
        images = [SITE_BASE + img.get("src") for img in el.iter("img", "IMG") if img.get("src")]
        sections.append(
            {
                "id": el.get("N"),
                "type": (el.get("TYPE") or "").lower(),
                "citation": meta.get("citation"),
                "heading": heading,
                "subpart": label(ancestor(el, "SUBPART", stop=part)),
                "subject_group": label(ancestor(el, "SUBJGRP", stop=part)),
                "url": ecfr_url(meta, date),
                "source_citation": element_text(cita) if cita is not None else None,
                "text": text,
                "images": images,
            }
        )

    heading = head_of(part)
    return {
        "source": "eCFR (Electronic Code of Federal Regulations)",
        "source_url": ecfr_url(part_meta, date),
        "title": heading,
        "date": date,
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metadata": {
            "cfr_title": TITLE,
            "cfr_title_name": "Banks and Banking",
            "chapter": label(chapter),
            "subchapter": label(subchapter),
            "part": part.get("N"),
            "citation": part_meta.get("citation") or f"{TITLE} CFR Part {part.get('N')}",
            "authority": part_notes(part, "AUTH"),
            "source_note": part_notes(part, "SOURCE"),
            "section_count": len(sections),
            "char_count": sum(len(s["text"]) for s in sections),
        },
        "sections": sections,
    }


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #


def make_session() -> requests.Session:
    session = requests.Session()
    # The eCFR API rejects uncompressed responses ("requires response compression").
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})
    return session


def latest_date(session: requests.Session) -> str:
    titles = session.get(TITLES_URL, timeout=30)
    titles.raise_for_status()
    for t in titles.json()["titles"]:
        if t["number"] == TITLE:
            return t["up_to_date_as_of"]
    raise RuntimeError(f"Title {TITLE} not found in {TITLES_URL}")


def download(session: requests.Session, date: str, filters: dict, dest: Path) -> Path:
    """Stream the XML to disk; Title 12 in full is too big to hold comfortably in memory."""
    url = FULL_URL.format(date=date, title=TITLE)
    log.info("Downloading %s %s", url, filters or "")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".xml.part")
    with session.get(url, params=filters, stream=True, timeout=(10, 600)) as resp:
        if resp.status_code == 404:
            raise SystemExit(f"eCFR has no Title {TITLE} content for {date} {filters or ''}: {resp.text[:200]}")
        resp.raise_for_status()
        written = 0
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):  # decoded (gunzipped) bytes
                fh.write(chunk)
                written += len(chunk)
    tmp.replace(dest)
    log.info("Saved raw XML to %s (%.1f MB)", dest, written / 1e6)
    return dest


# --------------------------------------------------------------------------- #
# Parse + write
# --------------------------------------------------------------------------- #


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def extract_parts(xml_path: Path, date: str, out_dir: Path, include_empty: bool) -> list[dict]:
    """Stream-parse the XML one PART at a time, writing each to its own JSON file."""
    index = []
    context = etree.iterparse(str(xml_path), events=("end",), tag="DIV5", huge_tree=True)
    for _, part in context:
        if part.get("TYPE") != "PART":
            continue
        record = parse_part(part, date)
        meta = record["metadata"]
        if meta["section_count"] or include_empty:
            path = out_dir / f"part-{meta['part']}.json"
            write_json(path, record)
            index.append(
                {
                    "part": meta["part"],
                    "title": record["title"],
                    "chapter": (meta["chapter"] or {}).get("id"),
                    "section_count": meta["section_count"],
                    "char_count": meta["char_count"],
                    "file": path.name,
                }
            )
            log.info("Part %s: %d sections -> %s", meta["part"], meta["section_count"], path.name)
        else:
            log.debug("Part %s has no sections (reserved); skipped", meta["part"])

        # Free the finished part and earlier finished parts. Other siblings are
        # kept: the chapter/subchapter HEAD is needed for later parts' metadata.
        part.clear()
        parent = part.getparent()
        if parent is not None:
            for sibling in list(part.itersiblings(preceding=True)):
                if sibling.tag == "DIV5":
                    parent.remove(sibling)
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", help="point-in-time date YYYY-MM-DD (default: latest available)")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--chapter", help="limit to one chapter, e.g. X for CFPB")
    scope.add_argument("--part", help="limit to one part, e.g. 1026 for Regulation Z")
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR / "ecfr")
    parser.add_argument("--xml-file", type=Path, help="parse an already-downloaded XML file instead of fetching")
    parser.add_argument("--refresh", action="store_true", help="re-download even if the raw XML is cached")
    parser.add_argument("--include-empty", action="store_true", help="also write reserved parts with no sections")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")

    session = make_session()
    date = args.date or latest_date(session)
    try:
        datetime.strptime(date, "%Y-%m-%d")
    except ValueError:
        parser.error(f"--date must be YYYY-MM-DD, got {date!r}")

    filters = {k: v for k, v in (("chapter", args.chapter), ("part", args.part)) if v}
    scope_tag = "".join(f"_{k}-{v}" for k, v in filters.items())

    if args.xml_file:
        xml_path = args.xml_file
    else:
        xml_path = DATA_DIR / "raw" / "ecfr" / f"title-{TITLE}_{date}{scope_tag}.xml"
        if xml_path.exists() and not args.refresh:
            log.info("Using cached %s (pass --refresh to re-download)", xml_path)
        else:
            download(session, date, filters, xml_path)

    out_dir = args.out_dir / f"title-{TITLE}" / date
    index = extract_parts(xml_path, date, out_dir, args.include_empty)
    if not index:
        log.error("No parts with sections found in %s", xml_path)
        return 1

    write_json(
        out_dir / f"index{scope_tag}.json",
        {
            "source": "eCFR (Electronic Code of Federal Regulations)",
            "source_url": FULL_URL.format(date=date, title=TITLE),
            "title": f"Title {TITLE} CFR - Banks and Banking",
            "date": date,
            "filters": filters,
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "parts": index,
        },
    )
    total = sum(p["section_count"] for p in index)
    log.info("Done: %d parts, %d sections written to %s", len(index), total, out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
