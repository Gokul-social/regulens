from datetime import date

import pytest

import src.ask.service as service
from src.ask.service import AskResult, AskUnavailable, answer_question
from src.common.models import RankedResult, SearchResult
from src.config import Settings
from tests.fakes import FakeChatModel, FakeEmbeddings


class _Reranker:
    def rerank(self, query, candidates, *, top_n=5):
        return [
            RankedResult(id=c.id, content=c.content, metadata=c.metadata, relevance_score=1.0, citation=c.id)
            for c in candidates[:top_n]
        ]


def _candidate() -> SearchResult:
    return SearchResult(id="a", content="Body.", metadata={}, score=1.0, rank=1)


def test_answer_question_uses_as_of(monkeypatch):
    captured = {}

    def fake_search(engine, embeddings, query, *, top_k, top_n, filters=None, as_of=None):
        captured.update(as_of=as_of, filters=filters)
        return [_candidate()]

    monkeypatch.setattr(service, "hybrid_search", fake_search)
    result = answer_question(
        object(), FakeEmbeddings(), _Reranker(), FakeChatModel(canned_response="Answer."), Settings(),
        "What is GST?", as_of=date(2025, 4, 1), filter_doc_type="act",
    )
    assert isinstance(result, AskResult)
    assert captured == {"as_of": date(2025, 4, 1), "filters": {"doc_type": "act"}}
    assert result.answer.endswith("Confirm with your CA.")
    assert [s.id for s in result.sources] == ["a"]


@pytest.mark.parametrize("missing", ["embeddings", "reranker", "llm"])
def test_unavailable_when_component_missing(missing):
    parts = {"embeddings": FakeEmbeddings(), "reranker": _Reranker(), "llm": FakeChatModel()}
    parts[missing] = None
    with pytest.raises(AskUnavailable) as err:
        answer_question(
            object(), parts["embeddings"], parts["reranker"], parts["llm"], Settings(),
            "secret question text", as_of=date(2025, 4, 1),
        )
    assert missing in str(err.value)
    assert "secret question text" not in str(err.value)


def test_unavailable_when_llm_missing():
    with pytest.raises(AskUnavailable):
        answer_question(object(), FakeEmbeddings(), _Reranker(), None, Settings(), "Q?", as_of=date(2025, 4, 1))


def test_unavailable_wraps_backend_error(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("db exploded for secret question text")

    monkeypatch.setattr(service, "hybrid_search", boom)
    with pytest.raises(AskUnavailable) as err:
        answer_question(
            object(), FakeEmbeddings(), _Reranker(), FakeChatModel(), Settings(),
            "secret question text", as_of=date(2025, 4, 1),
        )
    assert isinstance(err.value.__cause__, RuntimeError)
    assert "secret question text" not in str(err.value)
    assert "RuntimeError" in str(err.value)
