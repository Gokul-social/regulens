"""Retry + model fallback for answer generation.

Gemini models intermittently return 503 UNAVAILABLE ("high demand") or 429
RESOURCE_EXHAUSTED. `FallbackChat` retries a transient failure a few times
with capped exponential backoff, then moves on to the next configured model.
A non-transient error (bad request, auth, a bug) is re-raised at once: retrying
it would only burn quota.

It exposes just `invoke(messages)`, which is all `generate_answer` needs, so
the chain code stays unchanged. Log lines name a model and an exception type
only: never the question, the answer, or the provider's error message.
"""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Any, Callable, Sequence

import httpx
from google.genai import errors as genai_errors
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import ChatGoogleGenerativeAIError

from src.config import Settings

log = logging.getLogger("ask.llm")

_TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})
_TRANSIENT_STATUSES = frozenset({"UNAVAILABLE", "RESOURCE_EXHAUSTED", "INTERNAL", "BAD_GATEWAY", "DEADLINE_EXCEEDED"})
_TRANSIENT_MESSAGE = re.compile(r"\b(?:429|500|502|503|504|UNAVAILABLE|RESOURCE_EXHAUSTED|INTERNAL|BAD_GATEWAY|DEADLINE_EXCEEDED)\b")
_MAX_WAIT_S = 10.0


def _cause_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    current: BaseException | None = exc
    while current is not None and current not in chain:
        chain.append(current)
        current = current.__cause__
    return chain


def is_transient(exc: BaseException) -> bool:
    """True when another attempt could plausibly succeed (overload, rate limit,
    server error, timeout, connection failure).

    LangChain wraps the google-genai error, so the whole `__cause__` chain is
    inspected. A google-genai `APIError` carries a structured code and status,
    and is trusted over any message text: a 400 whose details mention "500
    tokens" must not be retried.
    """
    chain = _cause_chain(exc)
    for link in chain:
        if isinstance(link, genai_errors.APIError):
            return link.code in _TRANSIENT_CODES or (link.status or "") in _TRANSIENT_STATUSES
    for link in chain:
        if isinstance(link, (TimeoutError, httpx.TimeoutException, httpx.ConnectError)):
            return True
        if isinstance(link, ChatGoogleGenerativeAIError) and _TRANSIENT_MESSAGE.search(str(link)):
            return True
    return False


class FallbackChat:
    """Tries each (name, model) in order, up to `attempts` times each."""

    def __init__(
        self,
        models: Sequence[tuple[str, BaseChatModel]],
        *,
        attempts: int,
        wait_s: float,
        sleep: Callable[[float], Any] = time.sleep,
    ) -> None:
        if not models:
            raise ValueError("FallbackChat needs at least one model")
        if attempts < 1:
            raise ValueError("attempts must be at least 1")
        self.models = list(models)
        self.attempts = attempts
        self.wait_s = wait_s
        self._sleep = sleep

    def _backoff(self, retry_index: int) -> float:
        delay = self.wait_s * (2**retry_index) + random.uniform(0, self.wait_s)
        return min(_MAX_WAIT_S, delay)

    def invoke(self, messages: Any) -> AIMessage:
        last_error: BaseException | None = None
        for position, (name, model) in enumerate(self.models):
            for attempt in range(self.attempts):
                if attempt:
                    self._sleep(self._backoff(attempt - 1))
                try:
                    response = model.invoke(messages)
                except Exception as exc:
                    if not is_transient(exc):
                        raise
                    last_error = exc
                    continue
                if position:
                    log.info("answered by fallback model %s", name)
                return response
            outcome = "trying next" if position < len(self.models) - 1 else "no more fallbacks"
            log.warning("answer model %s unavailable (%s); %s", name, type(last_error).__name__, outcome)
        assert last_error is not None
        raise last_error


def _model_names(settings: Settings) -> list[str]:
    names = [settings.chat_model]
    for raw in settings.chat_fallback_models.split(","):
        name = raw.strip()
        if name and name not in names:
            names.append(name)
    return names


def build_chat_model(settings: Settings) -> FallbackChat:
    """One ChatGoogleGenerativeAI per configured model, primary first.

    `max_retries=1` disables the library's own retries (in langchain-google-genai
    4.x, 0 means "use Google's default", not "none"), so they don't multiply
    with ours. `timeout` bounds each request so a stalled call can't block the
    worker forever.
    """
    models = [
        (
            name,
            ChatGoogleGenerativeAI(
                model=name,
                google_api_key=settings.google_api_key,
                max_retries=1,
                timeout=settings.llm_timeout_s,
            ),
        )
        for name in _model_names(settings)
    ]
    return FallbackChat(models, attempts=settings.llm_retry_attempts, wait_s=settings.llm_retry_wait_s)
