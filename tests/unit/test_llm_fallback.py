"""Retry + model fallback for answer generation (src/ask/llm.py).

All models here are fakes; no test calls the real Gemini API, and `sleep` is
injected so retries cost no wall-clock time.
"""

from __future__ import annotations

import logging
from datetime import date

import httpx
import pytest
from google.genai import errors as genai_errors
from langchain_core.messages import AIMessage
from langchain_google_genai.chat_models import GoogleAPIError, GoogleInvalidRequestError
from pydantic import ValidationError

import src.ask.llm as llm_module
import src.ask.service as service
from src.api.chain import generate_answer
from src.ask.llm import FallbackChat, build_chat_model, is_transient
from src.ask.service import AskUnavailable, answer_question
from src.common.models import RankedResult, SearchResult
from src.config import Settings
from tests.fakes import FakeEmbeddings

QUESTION = "Does my firm with turnover of Rs 42 lakh need GST registration?"


def _server_error(code: int = 503, status: str = "UNAVAILABLE") -> genai_errors.ServerError:
    return genai_errors.ServerError(
        code, {"error": {"code": code, "message": "This model is currently experiencing high demand.", "status": status}}
    )


def _client_error(
    code: int = 400, status: str = "INVALID_ARGUMENT", message: str = "bad request"
) -> genai_errors.ClientError:
    return genai_errors.ClientError(code, {"error": {"code": code, "message": message, "status": status}})


def _langchain_503() -> GoogleAPIError:
    """What langchain-google-genai actually raises for a 503: a GoogleAPIError
    built from, and chained to, the google-genai ServerError."""
    cause = _server_error()
    try:
        raise GoogleAPIError(code=cause.code, response_json=cause.details, response=None) from cause
    except GoogleAPIError as exc:
        return exc


def _langchain_400(message: str = "bad request") -> GoogleInvalidRequestError:
    cause = _client_error(message=message)
    try:
        raise GoogleInvalidRequestError(f"Error calling model 'm' ({cause.status}): {cause}") from cause
    except GoogleInvalidRequestError as exc:
        return exc


class _ScriptedModel:
    """Fake chat model: each invoke pops the next outcome (an exception to raise
    or a string to answer with). Records the messages it was given."""

    def __init__(self, *outcomes) -> None:
        self.outcomes = list(outcomes)
        self.calls: list = []

    def invoke(self, messages):
        self.calls.append(messages)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return AIMessage(content=outcome)


class _Sleep:
    def __init__(self) -> None:
        self.waits: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


def _chat(models, *, attempts=2, wait_s=2.0, sleep=None) -> FallbackChat:
    return FallbackChat(models, attempts=attempts, wait_s=wait_s, sleep=sleep or _Sleep())


def test_primary_ok_no_fallback():
    primary, fallback = _ScriptedModel("Primary answer."), _ScriptedModel("Fallback answer.")
    sleep = _Sleep()
    response = _chat([("primary", primary), ("fallback", fallback)], sleep=sleep).invoke([("human", "Q")])
    assert response.text == "Primary answer."
    assert len(primary.calls) == 1
    assert fallback.calls == []
    assert sleep.waits == []


def test_transient_retries_then_succeeds_same_model():
    primary, fallback = _ScriptedModel(_langchain_503(), "Primary answer."), _ScriptedModel("Fallback answer.")
    sleep = _Sleep()
    response = _chat([("primary", primary), ("fallback", fallback)], sleep=sleep).invoke([("human", "Q")])
    assert response.text == "Primary answer."
    assert len(primary.calls) == 2
    assert fallback.calls == []
    assert len(sleep.waits) == 1
    assert 0 < sleep.waits[0] <= 10


def test_backoff_wait_is_capped_at_ten_seconds():
    primary = _ScriptedModel(_langchain_503())
    sleep = _Sleep()
    with pytest.raises(GoogleAPIError):
        _chat([("primary", primary)], attempts=6, wait_s=30.0, sleep=sleep).invoke([("human", "Q")])
    assert len(sleep.waits) == 5
    assert all(0 < w <= 10 for w in sleep.waits)


def test_falls_back_after_attempts_exhausted(caplog):
    primary, fallback = _ScriptedModel(_langchain_503()), _ScriptedModel("Fallback answer.")
    sleep = _Sleep()
    with caplog.at_level(logging.INFO, logger="ask.llm"):
        response = _chat([("primary-model", primary), ("fallback-model", fallback)], sleep=sleep).invoke(
            [("human", "Q")]
        )
    assert response.text == "Fallback answer."
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 1
    assert len(sleep.waits) == 1  # between primary's two attempts only
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert [r.getMessage() for r in warnings] == ["answer model primary-model unavailable (GoogleAPIError); trying next"]
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert [r.getMessage() for r in infos] == ["answered by fallback model fallback-model"]


def test_fallback_answer_keeps_footer_and_sources(monkeypatch):
    primary, fallback = _ScriptedModel(_langchain_503()), _ScriptedModel("Fallback says Section 22 applies.")
    chat = _chat([("primary", primary), ("fallback", fallback)])
    monkeypatch.setattr(service, "hybrid_search", lambda *a, **k: [_candidate()])
    result = answer_question(object(), FakeEmbeddings(), _Reranker(), chat, Settings(), QUESTION, as_of=date(2025, 4, 1))
    assert result.answer.startswith("Fallback says Section 22 applies.")
    assert result.answer.endswith("Confirm with your CA.")
    assert [s.id for s in result.sources] == ["a"]


def test_non_transient_raises_immediately():
    primary, fallback = _ScriptedModel(_langchain_400()), _ScriptedModel("Fallback answer.")
    sleep = _Sleep()
    with pytest.raises(GoogleInvalidRequestError):
        _chat([("primary", primary), ("fallback", fallback)], sleep=sleep).invoke([("human", "Q")])
    assert len(primary.calls) == 1
    assert fallback.calls == []
    assert sleep.waits == []


def test_non_transient_from_fallback_raises_immediately():
    primary, fallback = _ScriptedModel(_langchain_503()), _ScriptedModel(ValueError("bad"))
    with pytest.raises(ValueError):
        _chat([("primary", primary), ("fallback", fallback)]).invoke([("human", "Q")])
    assert len(fallback.calls) == 1


def test_all_fail_raises_last_transient():
    first_error, last_error = _langchain_503(), TimeoutError("read timed out")
    primary, fallback = _ScriptedModel(first_error), _ScriptedModel(last_error)
    with pytest.raises(TimeoutError) as err:
        _chat([("primary", primary), ("fallback", fallback)]).invoke([("human", "Q")])
    assert err.value is last_error
    assert len(primary.calls) == 2
    assert len(fallback.calls) == 2


def test_last_model_warning_says_no_more_fallbacks(caplog):
    primary, fallback = _ScriptedModel(_langchain_503()), _ScriptedModel(TimeoutError())
    with caplog.at_level(logging.WARNING, logger="ask.llm"), pytest.raises(TimeoutError):
        _chat([("primary-model", primary), ("fallback-model", fallback)]).invoke([("human", "Q")])
    assert [r.getMessage() for r in caplog.records] == [
        "answer model primary-model unavailable (GoogleAPIError); trying next",
        "answer model fallback-model unavailable (TimeoutError); no more fallbacks",
    ]


def test_is_transient_unwraps_cause_chain():
    wrapped = _langchain_503()
    assert isinstance(wrapped.__cause__, genai_errors.ServerError)
    assert is_transient(wrapped)

    # A generic wrapper around the google-genai error is still unwrapped.
    try:
        raise RuntimeError("chain failed") from _server_error()
    except RuntimeError as exc:
        assert is_transient(exc)


@pytest.mark.parametrize(
    "exc",
    [
        _server_error(503, "UNAVAILABLE"),
        _server_error(500, "INTERNAL"),
        _server_error(504, "DEADLINE_EXCEEDED"),
        _server_error(502, "BAD_GATEWAY"),
        _client_error(429, "RESOURCE_EXHAUSTED"),
        httpx.ReadTimeout("timed out"),
        httpx.ConnectError("connection refused"),
        TimeoutError(),
    ],
    ids=["503", "500", "504", "502", "429", "httpx-timeout", "httpx-connect", "timeout"],
)
def test_is_transient_true(exc):
    assert is_transient(exc)


@pytest.mark.parametrize(
    "exc",
    [
        _client_error(400, "INVALID_ARGUMENT"),
        _client_error(403, "PERMISSION_DENIED"),
        _langchain_400(),
        _langchain_400("Request of 500 tokens exceeds the limit"),
        ValueError("503 in a value error is not a Google error"),
        RuntimeError("boom"),
    ],
    ids=["400", "403", "langchain-400", "langchain-400-mentions-500", "value-error", "runtime-error"],
)
def test_is_transient_false(exc):
    assert not is_transient(exc)


def test_logs_contain_no_message_text(caplog):
    primary = _ScriptedModel(_langchain_503())
    fallback = _ScriptedModel(_langchain_503(), f"Answer about: {QUESTION}")
    chat = _chat([("primary", primary), ("fallback", fallback)])
    with caplog.at_level(logging.DEBUG):
        answer = generate_answer(chat, QUESTION, [])
    assert QUESTION in answer  # the fake echoed it, so it was available to leak
    assert caplog.records  # warnings + info were emitted
    assert QUESTION not in caplog.text
    assert "high demand" not in caplog.text  # nor the provider's error message


def test_build_chat_model_dedupes_and_orders(monkeypatch):
    built: list[dict] = []

    class _FakeGemini:
        def __init__(self, **kwargs) -> None:
            built.append(kwargs)

    monkeypatch.setattr(llm_module, "ChatGoogleGenerativeAI", _FakeGemini)
    settings = Settings(
        chat_model="gemini-4-hydrogen",
        chat_fallback_models="gemini-3.8-flash, gemini-4-hydrogen,",
        google_api_key="test-key",
        llm_retry_attempts=3,
        llm_retry_wait_s=0.5,
    )
    chat = build_chat_model(settings)
    assert isinstance(chat, FallbackChat)
    assert [name for name, _ in chat.models] == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    assert [kw["model"] for kw in built] == ["gemini-4-hydrogen", "gemini-3.8-flash"]
    # max_retries=1 is the library's "no retries" (0 means "use Google's default")
    assert all(kw["max_retries"] == 1 for kw in built)
    assert all(kw["google_api_key"] == "test-key" for kw in built)
    assert all(kw["timeout"] == 60.0 for kw in built)
    assert chat.attempts == 3
    assert chat.wait_s == 0.5


def test_build_chat_model_passes_timeout(monkeypatch):
    built: list[dict] = []
    monkeypatch.setattr(llm_module, "ChatGoogleGenerativeAI", lambda **kw: built.append(kw))
    build_chat_model(Settings(_env_file=None, google_api_key="k", llm_timeout_s=12.5))
    assert built and all(kw["timeout"] == 12.5 for kw in built)


def test_build_chat_model_defaults_give_real_fallback(monkeypatch):
    monkeypatch.setattr(llm_module, "ChatGoogleGenerativeAI", lambda **kw: object())
    chat = build_chat_model(Settings(_env_file=None, google_api_key="k"))
    assert [name for name, _ in chat.models][-1] == "gemini-3.5-flash-lite"
    assert len(chat.models) == 3


def test_settings_defaults():
    settings = Settings(_env_file=None)
    assert settings.chat_fallback_models == "gemini-3.8-flash,gemini-4-hydrogen,gemini-3.5-flash-lite"
    assert settings.llm_retry_attempts == 2
    assert settings.llm_retry_wait_s == 2.0
    assert settings.llm_timeout_s == 60.0


@pytest.mark.parametrize(
    "overrides",
    [{"llm_retry_attempts": 0}, {"llm_retry_wait_s": -1.0}, {"llm_timeout_s": 0}, {"llm_timeout_s": -5.0}],
    ids=["attempts-0", "wait-negative", "timeout-0", "timeout-negative"],
)
def test_settings_reject_invalid_retry_values(overrides):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **overrides)


class _Reranker:
    def rerank(self, query, candidates, *, top_n=5):
        return [
            RankedResult(id=c.id, content=c.content, metadata=c.metadata, relevance_score=1.0, citation=c.id)
            for c in candidates[:top_n]
        ]


def _candidate() -> SearchResult:
    return SearchResult(id="a", content="Body.", metadata={}, score=1.0, rank=1)


def test_answer_question_unavailable_when_all_models_fail(monkeypatch):
    monkeypatch.setattr(service, "hybrid_search", lambda *a, **k: [_candidate()])
    chat = _chat([("primary", _ScriptedModel(_langchain_503())), ("fallback", _ScriptedModel(_langchain_503()))])
    with pytest.raises(AskUnavailable) as err:
        answer_question(object(), FakeEmbeddings(), _Reranker(), chat, Settings(), QUESTION, as_of=date(2025, 4, 1))
    assert isinstance(err.value.__cause__, GoogleAPIError)
    assert QUESTION not in str(err.value)
