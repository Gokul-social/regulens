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

# Applied in this order; GSTIN must precede PAN (a GSTIN contains a PAN), and
# UDYAM must precede the digit-only rules. Privacy-first: where a number
# pattern is ambiguous we redact. PAN and IFSC refuse a letter directly before
# them (so they never match inside a longer word) but accept digits or
# underscores, so glued prefixes ("PAN_ABCDE1234F") are still caught.
_TAIL = r"(?![A-Za-z0-9])"
_NO_LETTER = r"(?<![A-Za-z])"
# Phone: optional +91 / 0, then 10 digits starting 6-9 with up to two spaces or
# hyphens between any two digits. A parenthesised first group is accepted only
# in the form "(987) 654 3210" (3-5 digits). Parentheses anywhere else are not
# allowed, so "section 73(10) 2023-24" is never read as a phone number.
_SEP = r"[ -]{0,2}"
_PHONE = (
    r"(?<!\d)(?:\+91[ -]?|0[ -]?)?(?:"
    + "|".join(rf"\([6-9]\d{{{n - 1}}}\)(?:{_SEP}\d){{{10 - n}}}" for n in (3, 4, 5))
    + rf"|[6-9](?:{_SEP}\d){{9}})(?!\d)(?!\.\d)"
)
_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("GSTIN", re.compile(r"(?<!\d)\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]" + _TAIL, _I)),
    ("EMAIL", re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9-]+(?:\.[A-Z0-9-]+)*\.[A-Z]{2,}", _I)),
    ("PAN", re.compile(_NO_LETTER + r"[A-Z]{5}\d{4}[A-Z]" + _TAIL, _I)),
    ("IFSC", re.compile(_NO_LETTER + r"[A-Z]{4}0[A-Z0-9]{6}" + _TAIL, _I)),
    ("UDYAM", re.compile(_NO_LETTER + r"UDYAM[ -][A-Z]{2}[ -]\d{2}[ -]\d{7}" + _TAIL, _I)),
    (
        # 12 contiguous digits, or 4-digit groups (12-digit Aadhaar, 16-digit
        # VID, cards) plus an optional short trailing group; all labelled ID.
        "ID",
        re.compile(
            r"(?<![\d+])(?:\d{12}(?!\d)"
            r"|\d{4}(?:[ -]+\d{4}){2,}(?:[ -]+\d{1,3})?(?!\d))(?!\.\d)"
        ),
    ),
    ("PHONE", re.compile(_PHONE)),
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
    if isinstance(known_names, str):
        known_names = (known_names,)
    # Our placeholder characters must never come from user input.
    text = text.replace(_OPEN, "").replace(_CLOSE, "")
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
