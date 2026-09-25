"""Small, dependency-free helpers shared across the indexing and retrieval
layers. Kept separate from src/common/models.py so importing a dataclass
never pulls in itertools/typing machinery unrelated to it."""

from __future__ import annotations

from itertools import islice
from pathlib import Path
from typing import Iterable, Iterator, Sequence, TypeVar

T = TypeVar("T")


def batched(iterable: Iterable[T], size: int) -> Iterator[list[T]]:
    """Yield successive lists of up to `size` items from `iterable`."""
    it = iter(iterable)
    while batch := list(islice(it, size)):
        yield batch


def to_vector_literal(vector: Sequence[float]) -> str:
    """Render a vector as pgvector's text literal, e.g. "[0.1,0.2,0.3]".

    Passed as a bound parameter and CAST(:v AS vector) in raw SQL, which
    works with any Postgres driver and avoids depending on a driver-specific
    vector type adapter.
    """
    return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"


def latest_ecfr_snapshot_dirs(data_dir: Path) -> list[Path]:
    """One directory per eCFR title: only its most recent scrape date, so
    ingesting after a re-scrape doesn't re-process every superseded
    snapshot that's ever accumulated on disk."""
    dirs: list[Path] = []
    for title_dir in sorted((data_dir / "ecfr").glob("title-*")):
        date_dirs = sorted(d for d in title_dir.iterdir() if d.is_dir())
        if date_dirs:
            dirs.append(date_dirs[-1])
    return dirs
