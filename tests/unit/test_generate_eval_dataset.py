from src.common.models import Chunk
from evals.generate_eval_dataset import (
    EvalGeneration,
    generate_eval_dataset,
    generate_eval_row,
    sample_chunks,
)
from tests.fakes import FakeChatModel


def _chunks(n: int) -> list[Chunk]:
    return [
        Chunk(text=f"Section {i} discusses creditor obligations under Regulation B.", metadata={"citation": f"12 CFR 1002.{i}"})
        for i in range(n)
    ]


def test_sample_chunks_is_deterministic_for_a_given_seed():
    chunks = _chunks(50)
    first = sample_chunks(chunks, 10, seed=42)
    second = sample_chunks(chunks, 10, seed=42)
    assert [c.metadata["citation"] for c in first] == [c.metadata["citation"] for c in second]


def test_sample_chunks_never_exceeds_available_chunks():
    chunks = _chunks(5)
    assert len(sample_chunks(chunks, 100, seed=1)) == 5


class _StructuredFakeLLM(FakeChatModel):
    def with_structured_output(self, schema):
        outer = self

        class _Wrapped:
            def invoke(self, messages):
                return EvalGeneration(
                    question="What does 12 CFR 1002 require of creditors?",
                    reference_answer="Creditors must comply with Regulation B's notice requirements.",
                )

        return _Wrapped()


def test_generate_eval_row_produces_a_row_tied_to_the_source_chunk():
    chunk = Chunk(text="Creditors must notify applicants within 30 days.", metadata={"citation": "12 CFR 1002.9"})
    llm = _StructuredFakeLLM()

    row = generate_eval_row(llm, chunk)

    assert row.citation == "12 CFR 1002.9"
    assert row.ground_truth_context == chunk.text
    assert row.question
    assert row.reference_answer


def test_generate_eval_dataset_produces_one_row_per_sampled_chunk():
    chunks = _chunks(10)
    llm = _StructuredFakeLLM()
    rows = generate_eval_dataset(llm, chunks, n=5, seed=1)
    assert len(rows) == 5
    assert len({r.citation for r in rows}) == 5
