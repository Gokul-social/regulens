"""Date-versioned Indian legal documents and the loader that reads them.

One JSON file under `data/india/**` is one `LegalDocument`. Each carries the
dates it was issued and is in force (`effective_from` / `effective_to`) so a
rule can be looked up as it stood on any given day.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel


class LegalDocument(BaseModel):
    doc_id: str
    title: str
    text: str
    source_url: str
    issuer: str
    doc_type: Literal["act", "rules", "notification", "circular", "go"]
    notification_no: str | None = None
    issue_date: date | None = None
    effective_from: date
    effective_to: date | None = None
    jurisdiction: Literal["central", "TN"]
    status: Literal["draft", "final", "repealed"]
    confidence: Literal["verified_primary", "secondary_only", "conflicting"]
    language: str = "en"


def load_legal_documents(data_dir: Path, *, include_sample: bool = False) -> list[LegalDocument]:
    """Read every `data_dir/india/**/*.json` file as one document, in sorted
    path order. A missing `india` directory means no documents. Two files with
    the same `(doc_id, effective_from)` raise `ValueError` naming both paths.
    The tracked placeholder under `india/sample/` is skipped unless
    `include_sample` is true."""
    root = Path(data_dir) / "india"
    if not root.is_dir():
        return []
    docs: list[LegalDocument] = []
    seen: dict[tuple[str, date], Path] = {}
    sample_dir = root / "sample"
    for path in sorted(root.rglob("*.json")):
        if not include_sample and sample_dir in path.parents:
            continue
        doc = LegalDocument.model_validate_json(path.read_text(encoding="utf-8"))
        key = (doc.doc_id, doc.effective_from)
        if key in seen:
            raise ValueError(
                f"duplicate (doc_id, effective_from) {key[0]!r}, {key[1]}: "
                f"{seen[key]} and {path}"
            )
        seen[key] = path
        docs.append(doc)
    return docs
