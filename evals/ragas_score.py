"""Stage B of the benchmark: reads evals/run_outputs.jsonl (written by
evals/run_benchmark.py in the main venv) and scores Faithfulness,
AnswerRelevancy, and LLMContextRecall with Ragas.

Runs ONLY in .venv-eval (see evals/requirements-eval.txt), never in the
main app's venv: every ragas release imports
langchain_community.chat_models.vertexai, which langchain-community 0.4+
(the line the main app needs for langchain-core 1.x) no longer ships. The
two dependency sets can't be installed together.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import AnswerRelevancy, Faithfulness, LLMContextRecall


def _judge():
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("GOOGLE_API_KEY is not set (see .env.example)")
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model="gemini-3.8-flash", google_api_key=api_key))
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", google_api_key=api_key)
    )
    return llm, embeddings


def score_outputs(rows: list[dict]) -> dict:
    llm, embeddings = _judge()
    metrics = [Faithfulness(), AnswerRelevancy(), LLMContextRecall()]

    def _score(config: str) -> dict:
        samples = [
            SingleTurnSample(
                user_input=row["question"],
                response=row[f"{config}_answer"],
                retrieved_contexts=row[f"{config}_contexts"],
                reference=row["reference_answer"],
            )
            for row in rows
        ]
        dataset = EvaluationDataset(samples=samples)
        result = evaluate(dataset=dataset, metrics=metrics, llm=llm, embeddings=embeddings, show_progress=False)
        df = result.to_pandas()
        return {
            f"{config}_faithfulness": float(df["faithfulness"].mean()),
            f"{config}_answer_relevancy": float(df["answer_relevancy"].mean()),
            f"{config}_llm_context_recall": float(df["context_recall"].mean()),
        }

    scores: dict = {}
    scores.update(_score("vector"))
    scores.update(_score("hybrid"))
    return scores


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-outputs", type=Path, default=Path("evals/run_outputs.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("evals/benchmark_results.json"))
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.run_outputs.read_text().splitlines() if line.strip()]
    scores = score_outputs(rows)
    args.out.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
