"""Compliance-constrained prompt and generation over reranked results.

The system prompt is deliberately strict: cite exact legal sections or
notifications for every claim, and say so explicitly rather than guess when the
retrieved context doesn't answer the question (see Review Focus in the
plan this implements).
"""

from __future__ import annotations

from typing import Sequence

from langchain_core.language_models.chat_models import BaseChatModel

from src.bot.messages import CA_FOOTER
from src.common.models import RankedResult

SYSTEM_PROMPT = (
    "You are a compliance research assistant. Answer strictly based on the provided "
    "statutory and notification context below. Cite the exact legal section or "
    "notification (for example, 'Section 9, CGST Act 2017' or 'Notification "
    "15/2025-Central Tax (Rate)') that supports each claim. "
    "If the provided context does not contain the answer, explicitly state that "
    "regulatory context is missing for this question — do not answer from general "
    "knowledge and do not guess. "
    "Mention the effective date of each cited rule. If a source is marked DRAFT or "
    "SOURCES DISAGREE, say so plainly. End every answer with: Confirm with your CA."
)


def _markers(result: RankedResult) -> str:
    prefix = ""
    if result.metadata.get("status") == "draft":
        prefix += "[DRAFT] "
    if result.metadata.get("confidence") == "conflicting":
        prefix += "[SOURCES DISAGREE] "
    if result.metadata.get("confidence") == "secondary_only":
        prefix += "[UNVERIFIED] "
    return prefix


def build_context(results: Sequence[RankedResult]) -> str:
    if not results:
        return "No regulatory context was retrieved for this question."
    blocks = [f"{_markers(r)}[{r.citation}] (relevance {r.relevance_score:.3f})\n{r.content}" for r in results]
    return "\n\n---\n\n".join(blocks)


def build_messages(question: str, context: str) -> list[tuple[str, str]]:
    return [
        ("system", SYSTEM_PROMPT),
        ("human", f"Context:\n{context}\n\nQuestion: {question}"),
    ]


def generate_answer(llm: BaseChatModel, question: str, results: Sequence[RankedResult]) -> str:
    context = build_context(results)
    messages = build_messages(question, context)
    response = llm.invoke(messages)
    # .text, not .content: newer Gemini models return content as a list of
    # blocks (text plus an opaque signature), and .text flattens either shape
    # to the plain string QueryResponse.answer expects.
    answer = response.text.rstrip()
    # The footer is guaranteed in code, not left to the model.
    if not answer.endswith(CA_FOOTER):
        answer += "\n\n" + CA_FOOTER
    return answer
