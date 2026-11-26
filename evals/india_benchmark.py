"""Indian retrieval benchmark: hit@5 and MRR over a golden question set,
for four retrieval modes (vector, keyword, hybrid, hybrid_rerank).

Each mode produces a ranked list of chunks, which is mapped to doc_ids,
de-duplicated in order, and cut to the first 5 unique documents:
- vector: vector search only.
- keyword: full-text search only.
- hybrid: vector + keyword fused with Reciprocal Rank Fusion.
- hybrid_rerank: the same fused candidates, ALL re-scored by the reranker,
  then the first 5 unique doc_ids (so it is compared like with like).

Run: python -m evals.india_benchmark [--modes all] [--as-of YYYY-MM-DD] [--golden PATH]
--golden defaults to the 12-question india_golden.jsonl; the realistic
owner-style set is evals/india_golden_realistic.jsonl.
Each question is embedded once and the vector is reused by every mode, so
`--modes all` on the 52-question set fits the free tier's 100 embeddings/min.
hybrid_rerank always loads the real cross-encoder (the app's default ranker
keeps fusion order, which would make it identical to hybrid).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Literal, Sequence

from src.compliance.clock import today_ist
from src.config import get_settings
from src.retrieval.hybrid_search import hybrid_search, keyword_search, vector_search
from src.retrieval.reranker import CrossEncoderReranker

Mode = Literal["vector", "keyword", "hybrid", "hybrid_rerank"]
MODES: tuple[str, ...] = ("vector", "keyword", "hybrid", "hybrid_rerank")
EMBEDDING_MODES = {"vector", "hybrid", "hybrid_rerank"}
GOLDEN_PATH = Path(__file__).parent / "india_golden.jsonl"
RESULTS_PATH = Path(__file__).parent / "india_benchmark_results.md"


class CachedEmbeddings:
    """Memoises embed_query so every mode reuses one vector per question."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}

    def embed_query(self, text: str) -> list[float]:
        if text not in self._cache:
            self._cache[text] = self._inner.embed_query(text)
        return self._cache[text]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._inner.embed_documents(texts)


def hit_at_k(ranked_doc_ids: Sequence[str], expected: Sequence[str], k: int = 5) -> float:
    return 1.0 if any(d in expected for d in ranked_doc_ids[:k]) else 0.0


def reciprocal_rank(ranked_doc_ids: Sequence[str], expected: Sequence[str]) -> float:
    for i, d in enumerate(ranked_doc_ids, start=1):
        if d in expected:
            return 1.0 / i
    return 0.0


def unique_doc_ids(results: Sequence) -> list[str]:
    """Map chunks to metadata['doc_id'], dropping repeats, keeping order."""
    seen: list[str] = []
    for r in results:
        doc_id = r.metadata.get("doc_id")
        if doc_id is not None and doc_id not in seen:
            seen.append(doc_id)
    return seen


def load_golden(path: Path = GOLDEN_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def parse_modes(value: str) -> list[str]:
    if value == "all":
        return list(MODES)
    modes = [m.strip() for m in value.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODES]
    if bad:
        raise ValueError(f"unknown mode(s): {', '.join(bad)}")
    return modes


def _retrieve(engine, embeddings, reranker, question: str, mode: str, as_of: date) -> list[str]:
    s = get_settings()
    if mode == "vector":
        results = vector_search(engine, embeddings, question, top_k=s.vector_top_k, as_of=as_of)
    elif mode == "keyword":
        results = keyword_search(engine, question, top_k=s.keyword_top_k, as_of=as_of)
    elif mode in ("hybrid", "hybrid_rerank"):
        results = hybrid_search(
            engine, embeddings, question, top_k=s.vector_top_k, top_n=s.fusion_top_n, as_of=as_of
        )
        if mode == "hybrid_rerank":
            results = reranker.rerank(question, results, top_n=len(results))
    else:
        raise ValueError(f"unknown mode: {mode}")
    return unique_doc_ids(results)[:5]


def run(engine, embeddings, reranker, rows: Sequence[dict], *, mode: Mode, as_of: date) -> dict:
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode}")
    hits: list[float] = []
    rrs: list[float] = []
    for row in rows:
        ranked = _retrieve(engine, embeddings, reranker, row["question"], mode, as_of)
        hits.append(hit_at_k(ranked, row["expected_doc_ids"], k=5))
        rrs.append(reciprocal_rank(ranked, row["expected_doc_ids"]))
    n = len(rows) or 1
    return {"hit@5": sum(hits) / n, "mrr": sum(rrs) / n}


def format_table(results: dict[str, dict]) -> str:
    lines = ["| mode | hit@5 | mrr |", "|---|---|---|"]
    for mode, m in results.items():
        lines.append(f"| {mode} | {m['hit@5']:.3f} | {m['mrr']:.3f} |")
    return "\n".join(lines) + "\n"


def format_results(golden_name: str, results: dict[str, dict]) -> str:
    return f"# India retrieval benchmark: {golden_name}\n\n" + format_table(results)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Indian retrieval benchmark")
    p.add_argument("--modes", default="all", help="comma list of vector,keyword,hybrid,hybrid_rerank or 'all'")
    p.add_argument("--as-of", type=date.fromisoformat, default=None)
    p.add_argument("--golden", type=Path, default=GOLDEN_PATH, help="golden question file (JSONL)")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        modes = parse_modes(args.modes)
    except ValueError as e:
        print(str(e), file=sys.stderr)
        return 1
    if not args.golden.is_file():
        print(f"golden file not found: {args.golden}", file=sys.stderr)
        return 1
    rows = load_golden(args.golden)
    as_of = args.as_of or today_ist()

    from src.api.main import _build_real_dependencies

    deps = _build_real_dependencies()
    if deps.embeddings is None and any(m in EMBEDDING_MODES for m in modes):
        print(
            "Embeddings unavailable (check GOOGLE_API_KEY); modes needing embeddings: "
            + ", ".join(m for m in modes if m in EMBEDDING_MODES),
            file=sys.stderr,
        )
        return 1
    reranker = None
    if "hybrid_rerank" in modes:
        try:
            reranker = CrossEncoderReranker(model_name=get_settings().reranker_model)
        except Exception as exc:
            print(f"Reranker unavailable ({type(exc).__name__}); cannot run hybrid_rerank.", file=sys.stderr)
            return 1

    embeddings = CachedEmbeddings(deps.embeddings) if deps.embeddings is not None else None
    results = {
        m: run(deps.engine, embeddings, reranker, rows, mode=m, as_of=as_of)  # type: ignore[arg-type]
        for m in modes
    }
    report = format_results(args.golden.name, results)
    print(report)
    RESULTS_PATH.write_text(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
