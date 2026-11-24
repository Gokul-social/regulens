"""The phase-1 corpus manifest: which Indian laws ReguLens ingests and the
legal metadata each one carries. `manifest.json` is the single list; the
India Code fetcher and the PDF importer both read it."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, model_validator

from src.legal.document import LegalDocument

DEFAULT_MANIFEST = Path(__file__).with_name("manifest.json")


class ManifestEntry(BaseModel):
    key: str
    short_title: str
    source: Literal["indiacode", "pdf"]
    act_id: str | None = None
    issuer: str
    doc_type: Literal["act", "rules", "notification", "circular", "go"]
    notification_no: str | None = None
    effective_from: date
    effective_to: date | None = None
    jurisdiction: Literal["central", "TN"]
    status: Literal["draft", "final", "repealed"]
    confidence: Literal["verified_primary", "secondary_only", "conflicting"]
    priority: int
    note: str = ""

    @model_validator(mode="after")
    def _indiacode_needs_act_id(self) -> ManifestEntry:
        if self.source == "indiacode" and not self.act_id:
            raise ValueError(f"manifest entry {self.key!r}: source=indiacode requires act_id")
        return self


def load_manifest(path: Path = DEFAULT_MANIFEST) -> list[ManifestEntry]:
    """Read the manifest, reject duplicate keys, and return entries ordered
    by `(priority, key)` so priority 1 loads first."""
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = [ManifestEntry.model_validate(row) for row in rows]
    keys = [e.key for e in entries]
    dupes = sorted({k for k in keys if keys.count(k) > 1})
    if dupes:
        raise ValueError(f"duplicate manifest keys: {', '.join(dupes)}")
    return sorted(entries, key=lambda e: (e.priority, e.key))


def build_section_document(
    entry: ManifestEntry, section_number: str, heading: str, text: str, source_url: str
) -> LegalDocument:
    """One section of a manifest law as a LegalDocument; the doc_id and title
    convention is shared by every importer."""
    return LegalDocument(
        doc_id=f"{entry.key}-s{section_number.lower()}",
        title=f"{entry.short_title}, Section {section_number}: {heading.rstrip('.')}",
        text=text,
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
