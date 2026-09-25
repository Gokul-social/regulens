"""Cross-encoder reranking of RRF-fused candidates.

`sentence_transformers` is imported lazily inside `CrossEncoderReranker.__init__`
rather than at module scope: importing it pulls in torch, which every other
module in this codebase (and every test that only needs the `Reranker`
Protocol, e.g. via a fake) should not have to pay for.
"""

from __future__ import annotations

from typing import Protocol, Sequence

from src.common.models import RankedResult, SearchResult, derive_citation


class Reranker(Protocol):
    def rerank(
        self, query: str, candidates: Sequence[SearchResult], *, top_n: int = 5
    ) -> list[RankedResult]: ...


class CrossEncoderReranker:
    def __init__(self, model_name: str = "BAAI/bge-reranker-base", device: str | None = None) -> None:
        from sentence_transformers import CrossEncoder

        self._model = CrossEncoder(model_name, device=device)

    def rerank(
        self, query: str, candidates: Sequence[SearchResult], *, top_n: int = 5
    ) -> list[RankedResult]:
        if not candidates:
            return []
        pairs = [(query, c.content) for c in candidates]
        scores = self._model.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda pair: float(pair[1]), reverse=True)[:top_n]
        return [
            RankedResult(
                id=c.id,
                content=c.content,
                metadata=c.metadata,
                relevance_score=float(score),
                citation=derive_citation(c.metadata),
            )
            for c, score in ranked
        ]
