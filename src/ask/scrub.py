"""Personal-data scrubber for owner questions.

Every question passes through ``scrub()`` before it is embedded or sent to an
LLM, so identifiers never leave the process. Pure functions, stdlib only.

Limitation: known names are matched as whole phrases. A business name such as
"Demo Fabricators" is not split into words, so "Fabricators" alone survives
(it is a generic word and redacting it would mangle legal questions).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

_I = re.IGNORECASE
_NOT_DIGIT_BEFORE = r"(?<!\d)"
_NOT_DIGIT_AFTER = r"(?!\d)"

# Applied in this order; GSTIN must precede PAN (a GSTIN contains a PAN).
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("GSTIN", re.compile(r"\b\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]\b", _I)),
    ("PAN", re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b", _I)),
    ("EMAIL", re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)*\.[A-Z]{2,}", _I)),
    ("IFSC", re.compile(r"\b[A-Z]{4}0[A-Z0-9]{6}\b", _I)),
    (
        "ID",
        re.compile(
            _NOT_DIGIT_BEFORE + r"(?<!\d[ -])(?<!\+)"
            r"(?:\d{12}|\d{4}([ -])\d{4}\1\d{4})"
            + _NOT_DIGIT_AFTER + r"(?![ -]\d)"
        ),
    ),
    (
        "PHONE",
        re.compile(
            _NOT_DIGIT_BEFORE + r"(?:\+91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}" + _NOT_DIGIT_AFTER
        ),
    ),
    (
        "ACCOUNT",
        re.compile(r"(?<!\d)(?<!\d,)(?<!\d\.)\d{9,18}(?!\d)(?!,\d)(?!\.\d)"),
    ),
]

# Placeholders keep later patterns from matching earlier replacements and let
# us report labels in order of occurrence.
_OPEN, _CLOSE = "", ""
_PLACEHOLDER = re.compile(f"{_OPEN}(\\d+){_CLOSE}")
_MIN_NAME_LEN = 3


@dataclass(frozen=True)
class ScrubResult:
    text: str
    redactions: list[str]  # category labels only, never the matched values


def _name_pattern(names: Iterable[str]) -> re.Pattern[str] | None:
    cleaned = {" ".join(n.split()) for n in names}
    usable = sorted((n for n in cleaned if len(n) >= _MIN_NAME_LEN), key=len, reverse=True)
    if not usable:
        return None
    alternatives = [r"\s+".join(re.escape(w) for w in n.split(" ")) for n in usable]
    return re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)", _I)


def scrub(text: str, known_names: Iterable[str] = ()) -> ScrubResult:
    """Replace personal identifiers in ``text`` with ``[CATEGORY]`` tokens."""
    labels: list[str] = []

    def replacer(label: str):
        def _sub(_match: re.Match[str]) -> str:
            labels.append(label)
            return f"{_OPEN}{len(labels) - 1}{_CLOSE}"

        return _sub

    patterns = list(_PATTERNS)
    name_re = _name_pattern(known_names)
    if name_re is not None:
        patterns.append(("NAME", name_re))

    out = text
    for label, pattern in patterns:
        out = pattern.sub(replacer(label), out)

    order: list[str] = []

    def resolve(match: re.Match[str]) -> str:
        label = labels[int(match.group(1))]
        order.append(label)
        return f"[{label}]"

    return ScrubResult(text=_PLACEHOLDER.sub(resolve, out), redactions=order)
