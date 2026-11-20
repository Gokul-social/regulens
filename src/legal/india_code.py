"""Fetch Acts section-by-section from India Code (a DSpace API) and write
one `LegalDocument` JSON per section.

Politeness: at most one request per second, a fixed User-Agent without any
email address, raw JSON cached per page so reruns cost nothing, 30 s timeout
and at most two retries per request.

Run: `python -m src.legal.india_code [--only KEY] [--data-dir data]`
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import tempfile
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import httpx
from bs4 import BeautifulSoup

from src.config import get_settings
from src.legal.manifest import ManifestEntry, build_section_document, load_manifest

logger = logging.getLogger(__name__)

USER_AGENT = "ReguLens/0.2 (+https://github.com/Gokul-social/regulens)"
HANDLE_URL = "https://indiacode.gov.in/handle/{handle}"
PAGE_SIZE = 100
TIMEOUT_S = 30.0
MAX_RETRIES = 2
_OMITTED = re.compile(r"^\[?\s*omitted\b", re.IGNORECASE)
_OMITTED_MAX_CHARS = 300


@dataclass
class IndiaCodeSection:
    section_number: str
    order: Decimal
    heading: str
    text: str
    item_url: str

    def __post_init__(self) -> None:
        self.order = Decimal(str(self.order))


def make_client() -> httpx.Client:
    return httpx.Client(headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_S, follow_redirects=True)


def _get_json(client: httpx.Client, url: str, params: dict, sleep_s: float) -> dict:
    """GET with at most MAX_RETRIES retries (backoff sleep_s, 2*sleep_s, ...)."""
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = client.get(url, params=params, headers={"User-Agent": USER_AGENT}, timeout=TIMEOUT_S)
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError as exc:
            if attempt == MAX_RETRIES:
                raise
            logger.warning("India Code request failed (%s); retry %d", exc, attempt + 1)
            time.sleep(sleep_s * 2**attempt)
    raise AssertionError("unreachable")


def _first(metadata: dict, key: str) -> str:
    values = metadata.get(key) or []
    return str(values[0].get("value", "")) if values else ""


def _html_to_text(html: str) -> str:
    """Plain text from India Code's section HTML. `<br>`/`<hr>` mark the
    paragraph breaks, so they become newlines; blank-line gaps are kept."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup.find_all(["br", "hr"]):
        tag.replace_with("\n")
    text = soup.get_text().replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def _item_url(item: dict, metadata: dict) -> str:
    match = re.search(r"/handle/(\d+/\d+)", _first(metadata, "dc.identifier.uri"))
    handle = match.group(1) if match else item.get("handle", "")
    return HANDLE_URL.format(handle=handle)


def _to_section(item: dict) -> IndiaCodeSection | None:
    metadata = item.get("metadata", {})
    number = _first(metadata, "dc.identifier.section_number")
    if not number:
        logger.warning("Skipping malformed section item %s: missing section_number", item.get("name"))
        return None
    raw_order = _first(metadata, "dc.identifier.order_number")
    try:
        order = Decimal(raw_order.strip())
        if not order.is_finite():
            raise InvalidOperation
    except InvalidOperation:
        logger.warning(
            "Skipping malformed section item %s: order_number %r is missing or not numeric",
            item.get("name"), raw_order,
        )
        return None
    text = _html_to_text(_first(metadata, "dc.identifier.section_page_note"))
    if not text or (len(text) < _OMITTED_MAX_CHARS and _OMITTED.match(text)):
        logger.info("Skipping empty/omitted section %s", number)
        return None
    return IndiaCodeSection(
        section_number=number,
        order=order,
        heading=_first(metadata, "dc.title"),
        text=text,
        item_url=_item_url(item, metadata),
    )


def _read_cache(path: Path) -> dict | None:
    """Cached page, or None when absent or unreadable (a corrupt file is a miss)."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        data["_embedded"]["searchResult"]["page"]["totalElements"]
        return data
    except (ValueError, KeyError, TypeError, OSError):
        logger.warning("Ignoring corrupt cache file %s; refetching", path)
        return None


def _write_cache(path: Path, data: dict) -> None:
    """Write via a temp file in the same directory, then rename, so a crash
    never leaves a half-written cache file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(data))
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def fetch_act_sections(
    client: httpx.Client,
    act_id: str,
    *,
    base_url: str,
    cache_dir: Path | None,
    sleep_s: float = 1.0,
) -> list[IndiaCodeSection]:
    """Fetch every SECTION item of an Act, page by page, sorted by order."""
    query = f'dc.identifier.act_id:"{act_id}" AND dc.identifier.collection:SECTION'
    items: list[dict] = []
    page = 0
    while True:
        cache_file = Path(cache_dir) / act_id / f"page-{page}.json" if cache_dir else None
        data = _read_cache(cache_file) if cache_file else None
        if data is None:
            params = {
                "query": query,
                "dsoType": "ITEM",
                "size": PAGE_SIZE,
                "page": page,
                "sort": "dc.identifier.order_number,ASC",
            }
            data = _get_json(client, f"{base_url}/discover/search/objects", params, sleep_s)
            if cache_file:
                _write_cache(cache_file, data)
            time.sleep(sleep_s)
        result = data["_embedded"]["searchResult"]
        objects = result.get("_embedded", {}).get("objects", [])
        items.extend(o["_embedded"]["indexableObject"] for o in objects)
        total = result["page"]["totalElements"]
        page += 1
        if not objects or len(items) >= total:
            break
    sections = [s for s in map(_to_section, items) if s is not None]
    return sorted(sections, key=lambda s: s.order)


def _order_str(order: Decimal) -> str:
    """15 -> "15", Decimal("15.10") -> "15.1" (no exponent notation)."""
    return format(order.normalize(), "f")


def _order_filename(order: Decimal) -> str:
    """Zero-padded integer part, then the fractional part when present:
    15 -> s0015.json, 15.1 -> s0015.1.json."""
    text = _order_str(order)
    whole, _, frac = text.partition(".")
    return f"s{int(whole):04d}" + (f".{frac}" if frac else "") + ".json"


def write_section_documents(entry: ManifestEntry, sections: list[IndiaCodeSection], out_dir: Path) -> int:
    """Write one LegalDocument JSON per section; returns how many."""
    target = Path(out_dir) / "indiacode" / entry.key
    target.mkdir(parents=True, exist_ok=True)
    for stale in target.glob("s*.json"):
        stale.unlink()
    seen: set[str] = set()
    for s in sections:
        doc = build_section_document(entry, s.section_number, s.heading, s.text, s.item_url)
        if doc.doc_id in seen:
            doc = doc.model_copy(update={"doc_id": f"{doc.doc_id}-o{_order_str(s.order)}"})
            logger.warning(
                "%s: duplicate section number %s; stored as %s", entry.key, s.section_number, doc.doc_id
            )
        seen.add(doc.doc_id)
        (target / _order_filename(s.order)).write_text(doc.model_dump_json(indent=2), encoding="utf-8")
    return len(sections)


def resolve_act_id(client: httpx.Client, title: str, *, base_url: str) -> list[tuple[str, str, str]]:
    """Look an Act up by title; returns `(act_id, state_name, name)` for each
    ACT-collection hit. Pick the `state_name == "CENTRAL"` one by hand."""
    params = {
        "query": f'dc.identifier.collection:ACT AND "{title}"',
        "dsoType": "ITEM",
        "size": 20,
    }
    data = _get_json(client, f"{base_url}/discover/search/objects", params, 0.0)
    objects = data["_embedded"]["searchResult"].get("_embedded", {}).get("objects", [])
    found = []
    for obj in objects:
        item = obj["_embedded"]["indexableObject"]
        meta = item.get("metadata", {})
        if _first(meta, "dc.identifier.collection") != "ACT":
            continue
        found.append(
            (
                _first(meta, "dc.identifier.act_id"),
                _first(meta, "dc.identifier.state_name"),
                item.get("name", ""),
            )
        )
    return found


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fetch Acts from India Code.")
    parser.add_argument("--only", help="manifest key to fetch (default: every indiacode entry)")
    parser.add_argument("--data-dir", default="data", type=Path)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    base_url = get_settings().india_code_base_url
    entries = [e for e in load_manifest() if e.source == "indiacode"]
    if args.only:
        entries = [e for e in entries if e.key == args.only]
        if not entries:
            parser.error(f"no indiacode manifest entry with key {args.only!r}")
    with make_client() as client:
        for entry in entries:
            sections = fetch_act_sections(
                client,
                entry.act_id,  # type: ignore[arg-type]
                base_url=base_url,
                cache_dir=args.data_dir / "raw" / "indiacode",
            )
            count = write_section_documents(entry, sections, args.data_dir / "india")
            logger.info("%s: wrote %d section files", entry.key, count)


if __name__ == "__main__":
    main()
