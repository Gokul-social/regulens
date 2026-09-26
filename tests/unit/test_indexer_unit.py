"""Pure-logic indexer tests that don't need a live Postgres -- see
tests/integration/test_indexer.py for the DB-backed ones."""

from src.common.models import IngestStats
from src.indexing.indexer import exit_code_for


def test_exit_code_is_zero_with_no_errors():
    assert exit_code_for(IngestStats(inserted=5, updated=2, errors=[])) == 0


def test_exit_code_is_nonzero_when_any_row_errors_even_if_others_succeeded():
    # Regression guard: `main()` used to return 0 whenever at least one row
    # succeeded, silently hiding partial-batch failures from anything that
    # only checks the process exit code.
    stats = IngestStats(inserted=10, updated=3, errors=["one bad batch"])
    assert exit_code_for(stats) == 1


def test_exit_code_is_nonzero_when_nothing_succeeded_either():
    stats = IngestStats(inserted=0, updated=0, errors=["everything failed"])
    assert exit_code_for(stats) == 1


# --- Rate-limit handling ---------------------------------------------------
# Gemini's free tier caps embedding at ~100 chunks/minute and answers with a
# 429 RESOURCE_EXHAUSTED that says how long to wait. These tests use a fake
# embeddings client that fails like that, and replace time.sleep so they run
# instantly while still recording how long the indexer *would* have waited.

import pytest
from langchain_core.embeddings import Embeddings

import src.indexing.indexer as indexer_module
from src.common.models import Chunk
from src.indexing.indexer import EMBED_BATCH_SIZE, embed_chunks

RATE_LIMIT_MSG = (
    "Error embedding content (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. "
    "You exceeded your current quota. Please retry in 47.18s."
)


class _FlakyEmbeddings(Embeddings):
    """Raises a rate-limit error for the first `failures` calls, then works.
    Records the size of every embed_documents call it receives."""

    def __init__(self, failures: int, message: str = RATE_LIMIT_MSG):
        self.failures = failures
        self.message = message
        self.call_sizes: list[int] = []

    def embed_documents(self, texts):
        self.call_sizes.append(len(texts))
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError(self.message)
        return [[0.1, 0.2, 0.3] for _ in texts]

    def embed_query(self, text):
        return [0.1, 0.2, 0.3]


def _chunks(n: int) -> list[Chunk]:
    return [Chunk(text=f"chunk {i}", metadata={"chunk_index": i}) for i in range(n)]


@pytest.fixture()
def recorded_sleeps(monkeypatch):
    waits: list[float] = []
    monkeypatch.setattr(indexer_module.time, "sleep", lambda s: waits.append(s))
    return waits


def test_embed_chunks_waits_the_server_suggested_time_then_retries(recorded_sleeps):
    fake = _FlakyEmbeddings(failures=2)

    embedded = embed_chunks(_chunks(3), fake)

    assert len(embedded) == 3
    assert len(recorded_sleeps) == 2
    # Waits at least as long as the server asked (47.18s), plus a small margin.
    assert all(47.18 <= w <= 60 for w in recorded_sleeps)


def test_embed_chunks_never_sends_more_than_one_api_call_worth_per_request(recorded_sleeps):
    # The client library splits a call into several HTTP requests past 100
    # texts or ~20,000 estimated tokens. If a later one is rate-limited, the
    # whole call raises and the earlier, already-counted results are thrown
    # away -- a real deploy looped this way, burning quota and saving nothing.
    fake = _FlakyEmbeddings(failures=0)

    embed_chunks(_chunks(250), fake)

    assert max(fake.call_sizes) <= EMBED_BATCH_SIZE == 5
    assert sum(fake.call_sizes) == 250


def test_embed_batch_size_fits_one_http_request_for_the_largest_real_chunk():
    # Guards the EMBED_BATCH_SIZE rationale with the client library's own
    # splitting rule: EMBED_BATCH_SIZE copies of a worst-case chunk (dense,
    # punctuation-heavy, at the chunker's 3,000-char cap) must still go out
    # as a single HTTP request.
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    worst_case_chunk = ("(a) " + "Regulation B, 12 CFR 1002.9(a)(1)(i). " * 80)[:3000]
    requests = GoogleGenerativeAIEmbeddings._prepare_batches([worst_case_chunk] * EMBED_BATCH_SIZE, 100)

    assert len(requests) == 1


def test_embed_chunks_gives_up_with_a_clear_message_after_max_retries(recorded_sleeps):
    fake = _FlakyEmbeddings(failures=10_000)

    with pytest.raises(RuntimeError, match="still rate-limited"):
        embed_chunks(_chunks(1), fake, max_retries=3)

    assert len(recorded_sleeps) == 3


def test_embed_chunks_does_not_retry_errors_that_are_not_rate_limits(recorded_sleeps):
    fake = _FlakyEmbeddings(failures=1, message="400 INVALID_ARGUMENT: bad request")

    with pytest.raises(RuntimeError, match="INVALID_ARGUMENT"):
        embed_chunks(_chunks(1), fake)

    assert recorded_sleeps == []


def test_embed_chunks_stops_immediately_on_the_daily_quota(recorded_sleeps):
    # The free tier also caps embeddings at 1,000/day. Google's error still
    # says "Please retry in 2.5s", but retrying can't succeed until the next
    # day -- a real run sat retrying for 30 minutes. Fail fast instead.
    daily = (
        "429 RESOURCE_EXHAUSTED. Quota exceeded for metric: "
        "generativelanguage.googleapis.com/embed_content_free_tier_requests, limit: 1000 "
        "'quotaId': 'EmbedContentRequestsPerDayPerUserPerProjectPerModel-FreeTier' "
        "Please retry in 2.505542815s."
    )
    fake = _FlakyEmbeddings(failures=10_000, message=daily)

    with pytest.raises(RuntimeError, match="Daily embedding quota"):
        embed_chunks(_chunks(1), fake)

    assert recorded_sleeps == []
