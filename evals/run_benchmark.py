"""Stage A of the benchmark: runs pure-vector and hybrid+reranked retrieval
plus generation for every eval row, computes Hit Rate@5 and a lexical
context-recall metric directly, and writes evals/run_outputs.jsonl for
Stage B (evals/ragas_score.py). Stage B runs in a separate venv,
.venv-eval, because ragas can't be installed alongside this app's
langchain version (see that file's docstring).
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import Engine

from src.api.chain import generate_answer
from src.common.models import RankedResult, SearchResult, derive_citation
from src.retrieval.hybrid_search import hybrid_search, vector_search
from src.retrieval.reranker import Reranker

log = logging.getLogger("run_benchmark")


def hit_rate_at_k(
    results: Sequence[SearchResult] | Sequence[RankedResult], ground_truth_context: str, *, k: int = 5
) -> bool:
    for r in list(results)[:k]:
        if ground_truth_context.strip() and ground_truth_context.strip() in r.content:
            return True
    return False


def lexical_context_recall(
    results: Sequence[SearchResult] | Sequence[RankedResult], ground_truth_context: str
) -> float:
    """Fraction of the ground-truth context's words covered by the retrieved
    contexts — a fast, dependency-free stand-in for Ragas' LLM-graded
    context recall, used for the always-available part of the report."""
    truth_words = set(ground_truth_context.lower().split())
    if not truth_words:
        return 0.0
    retrieved_words: set[str] = set()
    for r in results:
        retrieved_words.update(r.content.lower().split())
    return len(truth_words & retrieved_words) / len(truth_words)


def run_stage_a(
    engine: Engine,
    embeddings: Embeddings,
    reranker: Reranker,
    llm: BaseChatModel,
    eval_rows: list,
    *,
    top_k: int = 20,
    top_n: int = 15,
    final_top_n: int = 5,
) -> list[dict]:
    outputs: list[dict] = []
    for i, row in enumerate(eval_rows):
        vector_results = vector_search(engine, embeddings, row.question, top_k=final_top_n)
        hybrid_candidates = hybrid_search(engine, embeddings, row.question, top_k=top_k, top_n=top_n)
        hybrid_results = reranker.rerank(row.question, hybrid_candidates, top_n=final_top_n)

        vector_answer = generate_answer(llm, row.question, [
            RankedResult(id=r.id, content=r.content, metadata=r.metadata, relevance_score=r.score, citation=derive_citation(r.metadata))
            for r in vector_results
        ])
        hybrid_answer = generate_answer(llm, row.question, hybrid_results)

        outputs.append(
            {
                "question": row.question,
                "reference_answer": row.reference_answer,
                "ground_truth_context": row.ground_truth_context,
                "citation": row.citation,
                "vector_hit_at_5": hit_rate_at_k(vector_results, row.ground_truth_context, k=5),
                "hybrid_hit_at_5": hit_rate_at_k(hybrid_results, row.ground_truth_context, k=5),
                "vector_context_recall": lexical_context_recall(vector_results, row.ground_truth_context),
                "hybrid_context_recall": lexical_context_recall(hybrid_results, row.ground_truth_context),
                "vector_contexts": [r.content for r in vector_results],
                "hybrid_contexts": [r.content for r in hybrid_results],
                "vector_answer": vector_answer,
                "hybrid_answer": hybrid_answer,
            }
        )
        log.info("Scored row %d/%d", i + 1, len(eval_rows))
    return outputs


def summarize(outputs: list[dict]) -> dict:
    n = len(outputs) or 1
    return {
        "vector": {
            "hit_rate@5": sum(o["vector_hit_at_5"] for o in outputs) / n,
            "context_recall": sum(o["vector_context_recall"] for o in outputs) / n,
        },
        "hybrid_reranked": {
            "hit_rate@5": sum(o["hybrid_hit_at_5"] for o in outputs) / n,
            "context_recall": sum(o["hybrid_context_recall"] for o in outputs) / n,
        },
    }


def render_markdown_table(summary: dict) -> str:
    lines = ["| Config | " + " | ".join(next(iter(summary.values())).keys()) + " |"]
    lines.append("| --- | " + " | ".join("---" for _ in next(iter(summary.values()))) + " |")
    for config, metrics in summary.items():
        lines.append("| " + config + " | " + " | ".join(f"{v:.3f}" for v in metrics.values()) + " |")
    return "\n".join(lines)


def main() -> int:
    from langchain_google_genai import ChatGoogleGenerativeAI
    from sqlalchemy import create_engine

    from evals.generate_eval_dataset import EvalRow
    from src.common.embeddings import build_embeddings
    from src.config import get_settings
    from src.retrieval.reranker import CrossEncoderReranker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dataset", type=Path, default=Path("evals/eval_dataset.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("evals/run_outputs.jsonl"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    if not settings.google_api_key:
        raise SystemExit("GOOGLE_API_KEY is not set (see .env.example)")

    rows = [EvalRow(**json.loads(line)) for line in args.eval_dataset.read_text().splitlines() if line.strip()]
    engine = create_engine(settings.database_url)
    embeddings = build_embeddings(settings)
    llm = ChatGoogleGenerativeAI(model=settings.chat_model, google_api_key=settings.google_api_key)
    reranker = CrossEncoderReranker(model_name=settings.reranker_model)

    outputs = run_stage_a(engine, embeddings, reranker, llm, rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in outputs:
            fh.write(json.dumps(row) + "\n")

    summary = summarize(outputs)
    print(render_markdown_table(summary))
    log.info(
        "Stage A done: %d rows -> %s. Run `.venv-eval/bin/python evals/ragas_score.py` next "
        "to add Faithfulness/AnswerRelevancy/LLMContextRecall.",
        len(outputs), args.out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
