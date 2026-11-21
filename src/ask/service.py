"""Shared question-answering pipeline used by the HTTP API and the bot:
hybrid retrieval, rerank, then compliance-constrained generation.

Takes explicit components (not AppDependencies) so it never imports
src/api/main.py. Error messages deliberately omit the question text.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import Engine

from src.api.chain import generate_answer
from src.common.models import RankedResult
from src.config import Settings
from src.retrieval.hybrid_search import build_metadata_filter, hybrid_search
from src.retrieval.reranker import Reranker


@dataclass(frozen=True)
class AskResult:
    answer: str
    sources: list[RankedResult]


class AskUnavailable(Exception):
    """Retrieval or generation could not run (missing component or backend error)."""


def answer_question(
    engine: Engine,
    embeddings: Embeddings | None,
    reranker: Reranker | None,
    llm: BaseChatModel | None,
    settings: Settings,
    question: str,
    *,
    as_of: date,
    filter_doc_type: str | None = None,
) -> AskResult:
    for name, component in (("embeddings", embeddings), ("reranker", reranker), ("llm", llm)):
        if component is None:
            raise AskUnavailable(f"{name} is not configured")

    filters = build_metadata_filter(filter_doc_type) or None
    try:
        candidates = hybrid_search(
            engine,
            embeddings,
            question,
            top_k=settings.vector_top_k,
            top_n=settings.fusion_top_n,
            filters=filters,
            as_of=as_of,
        )
        ranked = reranker.rerank(question, candidates, top_n=settings.final_top_n)
        answer = generate_answer(llm, question, ranked)
    except Exception as exc:
        raise AskUnavailable(f"Retrieval or generation failed ({type(exc).__name__})") from exc
    return AskResult(answer=answer, sources=ranked)


def make_ask(engine, embeddings, reranker, llm, settings: Settings):
    """The `ask` callable the bot handler takes: question text in, AskResult out.

    The caller (handle_update) is responsible for scrubbing before calling it.
    """
    from src.compliance.clock import today_ist

    return lambda question: answer_question(
        engine, embeddings, reranker, llm, settings, question, as_of=today_ist()
    )
