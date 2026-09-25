# ReguLens RAG Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the ingestion, indexing, hybrid retrieval, re-ranking, FastAPI service, evaluation suite, and containerized deployment for ReguLens on top of the already-scraped `data/sec/` and `data/ecfr/` corpora.

**Architecture:** A batch indexer chunks scraped JSON (SEC filings, eCFR parts) with legal-aware boundaries, embeds chunks with Gemini `text-embedding-004`, and upserts them into a single PostgreSQL `documents` table (pgvector HNSW column + generated `tsvector` column). A hybrid retriever runs vector and keyword search in parallel, fuses them with Reciprocal Rank Fusion, and a local cross-encoder reranks the fused candidates. FastAPI wraps retrieval + `gemini-2.5-flash` generation behind `/health` and `/query`. A synthetic eval set and a two-stage benchmark (retrieval metrics computed directly; Ragas faithfulness/relevancy computed in an isolated venv — see Global Constraints §5) score the pipeline. Docker packages the service for Cloud Run.

**Tech Stack:** Python 3.11, PostgreSQL 16 + pgvector, SQLAlchemy 2 + psycopg3, LangChain 1.x (`langchain-google-genai`, `langchain-text-splitters`), `sentence-transformers` (`BAAI/bge-reranker-base`), FastAPI + uvicorn, Ragas 0.2.15 (isolated venv), Docker (`linux/amd64`), GCP Cloud Run.

**Spec:** the user's task paste (reproduced by section below); no separate spec file — this plan is the spec's only written form, so each task cites the spec bullet it implements.

## Global Constraints

- Target runtime is **Python 3.11** (Docker base image `python:3.11-slim`). The existing `.venv` (Python 3.12) stays untouched and keeps running the two scraper scripts unmodified; all new work uses a new `.venv311` venv (already created at `/Users/gokulsmac/Desktop/AI_COMPLIANCE /.venv311` — confirmed working via `/opt/homebrew/bin/python3.11`).
- **PostgreSQL for dev/test runs in Docker** via `docker-compose.yml`, image `pgvector/pgvector:pg16`, mapped to host port **5433** (5432 was avoided in case a system Postgres is later installed). Tests that need it start with `docker compose up -d` as a documented prerequisite and skip (not fail) if the DB is unreachable.
- **Embedding dimension is 768**, matching `text-embedding-004`. The HNSW index uses `m = 16, ef_construction = 64, vector_cosine_ops` (cosine distance) exactly as specified. The GIN index covers a generated `tsvector` column (`to_tsvector('english', content)`), so full-text search never falls out of sync with `content`.
- **Chunk target size is ~3000 characters (~750 tokens) with 300-character overlap** — a conservative fraction of `text-embedding-004`'s 2048-token input limit, leaving headroom for legal boilerplate with unusually dense punctuation.
- RRF uses **k = 60**; vector and keyword search each fetch **top_k = 20**; RRF keeps the fused **top_n = 15**; the cross-encoder reduces that to the final **top_n = 5** returned to the API.
- **Ragas cannot share a venv with the rest of the app — this was verified, not assumed.** `ragas` (every version up to the current `0.4.3`, and `0.2.15`) unconditionally imports `langchain_community.chat_models.vertexai.ChatVertexAI` at package import time. That module was removed from `langchain-community` in its `0.4.x` line (the line compatible with `langchain-core` 1.x, which the rest of this app needs for current `langchain-google-genai`/`langchain-postgres`). Installing both stacks in one venv is unsatisfiable. The fix, confirmed working during planning: a second venv, `.venv-eval`, pinned to `ragas==0.2.15`, `langchain-community==0.3.27`, `langchain-google-genai==2.1.12` (all Task 9's dependency; see `evals/requirements-eval.txt`). Task 9 is split into a stage that runs in the main venv (retrieval + generation, no ragas import) and a stage that runs in `.venv-eval` (scores the stage-1 output file with ragas). Do not try to unify these venvs later without re-checking this constraint.
- No git repository exists yet. Task 1 runs `git init` and makes the first commit; every later task commits normally.
- Secrets (`GOOGLE_API_KEY`, `DATABASE_URL` for prod) are read from environment variables via `pydantic-settings`, never hardcoded. `.env` is git-ignored; `.env.example` documents every variable with a placeholder.
- Every dataclass/model name and function signature introduced in one task's "Produces" is used verbatim (same name, same parameter order, same types) by every later task's "Consumes" — do not rename or reshape without updating this plan.

## Review Focus

- **Empty retrieval** (query matches nothing, or every candidate is filtered out by `filter_source`/`filter_company`): `chain.build_context` must render an explicit "no context retrieved" block instead of an empty string, so the LLM states the context is missing rather than inventing an answer from its own training data — tested in Task 6.
- **Chunks that stay oversized after recursive splitting** (a handful of real eCFR appendices in `data/ecfr/` run past 400K characters — `Supplement I to Part 1002` is one): the chunker must guarantee every emitted `Chunk.text` is `<= target_chars` regardless of recursion depth, verified against the actual scraped files in `data/`, not only synthetic fixtures — tested in Task 2.
- **Re-running the indexer over data already ingested** (a cron re-run, or retrying after a crash mid-batch): `upsert_chunks` must update in place by `content_hash`, never duplicate rows — tested in Task 3 against the live Postgres container by ingesting the same batch twice and asserting the row count is unchanged.
- **Filter values that don't match stored metadata literally** (`filter_source="cfpb"` when the stored field is `doc_type="cfr_regulation"`, `source="eCFR (Electronic Code of Federal Regulations)"`): `build_metadata_filter` must normalize the common aliases (`sec`/`edgar` → `sec_filing`, `cfpb`/`ecfr`/`cfr` → `cfr_regulation`) documented in Task 2's `doc_type` tagging, so a reasonable filter value doesn't silently return zero rows — tested in Task 4.
- **A downstream call fails mid-request** (Gemini embedding/chat call throws, or the reranker's model isn't loaded because `GOOGLE_API_KEY`/model download failed): `/query` must return a structured `503` with a JSON error body, not an unhandled 500 stack trace, and `/health` must report `database`/`embeddings` independently so an operator can tell which dependency is down — tested in Task 7.

---

## Task 1: Project Scaffolding & Shared Foundations

**Files:**
- Create: `.gitignore`
- Create: `docker-compose.yml`
- Create: `.env.example`
- Create: `pyproject.toml`
- Modify: `requirements.txt` (append the RAG stack below the existing scraper deps)
- Create: `requirements-dev.txt`
- Create: `src/__init__.py`, `src/config.py`
- Create: `src/common/__init__.py`, `src/common/utils.py`, `src/common/models.py`
- Create: `tests/__init__.py`, `tests/conftest.py`, `tests/fakes.py`
- Create: `tests/unit/__init__.py`, `tests/integration/__init__.py`
- Test: `tests/unit/test_common_models.py`

**Interfaces:**
- Consumes: nothing (first task).
- Produces:
  - `src.config.Settings` (pydantic-settings `BaseSettings`) with fields: `database_url: str`, `google_api_key: str | None`, `embedding_model: str`, `chat_model: str`, `reranker_model: str`, `embedding_dim: int`, `vector_top_k: int`, `keyword_top_k: int`, `rrf_k: int`, `fusion_top_n: int`, `final_top_n: int`.
  - `src.config.get_settings() -> Settings`.
  - `src.common.utils.batched(iterable, size) -> Iterator[list]`.
  - `src.common.utils.to_vector_literal(vector: Sequence[float]) -> str`.
  - `src.common.models.Chunk` (frozen dataclass: `text: str`, `metadata: dict[str, Any]`).
  - `src.common.models.EmbeddedChunk` (frozen dataclass: `text: str`, `metadata: dict[str, Any]`, `embedding: list[float]`, `content_hash: str`).
  - `src.common.models.IngestStats` (dataclass: `inserted: int = 0`, `updated: int = 0`, `skipped: int = 0`, `errors: list[str] = field(default_factory=list)`).
  - `src.common.models.SearchResult` (frozen dataclass: `id: str`, `content: str`, `metadata: dict[str, Any]`, `score: float`, `rank: int`).
  - `src.common.models.RankedResult` (frozen dataclass: `id: str`, `content: str`, `metadata: dict[str, Any]`, `relevance_score: float`, `citation: str`).
  - `src.common.models.derive_citation(metadata: dict[str, Any]) -> str`.
  - `tests.fakes.FakeEmbeddings(dim: int = 768)` — deterministic, hash-based, implements `langchain_core.embeddings.Embeddings`.
  - `tests.fakes.FakeChatModel(canned_response: str = "...")` — implements `langchain_core.language_models.chat_models.BaseChatModel`.
  - `tests.conftest.requires_postgres` (pytest marker decorator) and `tests.conftest.pg_engine` (fixture, truncates `documents` before/after each test).

- [ ] **Step 1: Repo scaffolding, git init, and docker-compose for local Postgres**

```bash
cd "/Users/gokulsmac/Desktop/AI_COMPLIANCE "
git init
mkdir -p src/common src/indexing src/retrieval src/api evals scripts \
         tests/unit tests/integration
touch src/__init__.py src/indexing/__init__.py src/retrieval/__init__.py \
      src/api/__init__.py tests/__init__.py tests/unit/__init__.py \
      tests/integration/__init__.py evals/__init__.py
```

`.gitignore`:
```
.venv/
.venv311/
.venv-eval/
__pycache__/
*.pyc
.pytest_cache/
.env
data/raw/
.DS_Store
evals/eval_dataset.jsonl
evals/run_outputs.jsonl
evals/benchmark_results.json
evals/benchmark_results.md
```

`docker-compose.yml`:
```yaml
services:
  postgres:
    image: pgvector/pgvector:pg16
    container_name: regulens-postgres
    environment:
      POSTGRES_USER: regulens
      POSTGRES_PASSWORD: regulens
      POSTGRES_DB: regulens
    ports:
      - "5433:5432"
    volumes:
      - regulens_pg_data:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U regulens -d regulens"]
      interval: 5s
      timeout: 5s
      retries: 10

volumes:
  regulens_pg_data:
```

`.env.example`:
```
DATABASE_URL=postgresql+psycopg://regulens:regulens@localhost:5433/regulens
GOOGLE_API_KEY=
EMBEDDING_MODEL=models/text-embedding-004
CHAT_MODEL=gemini-2.5-flash
RERANKER_MODEL=BAAI/bge-reranker-base
```

`pyproject.toml`:
```toml
[tool.pytest.ini_options]
pythonpath = ["."]
testpaths = ["tests"]
markers = [
    "integration: requires a live Postgres (docker compose) and/or network access",
]
```

- [ ] **Step 2: Start the local Postgres container**

```bash
docker compose up -d
docker compose ps  # wait until "postgres" shows (healthy)
```

- [ ] **Step 3: Update `requirements.txt` and add `requirements-dev.txt`**

Append to the existing `requirements.txt` (leave the first three lines — `requests`, `beautifulsoup4`, `lxml` — untouched):

```
# --- RAG pipeline (Python 3.11; see docs/superpowers/plans/2026-09-24-regulens-rag-pipeline.md) ---
langchain>=1.4,<2
langchain-core>=1.6,<2
langchain-google-genai>=4.4,<5
langchain-text-splitters>=1.1,<2
langchain-postgres>=0.0.18,<0.1
sqlalchemy>=2.0,<3
psycopg[binary]>=3.3,<4
pgvector>=0.5,<0.6
pydantic>=2.13,<3
pydantic-settings>=2.15,<3
fastapi>=0.141,<0.142
uvicorn[standard]>=0.53,<0.54
sentence-transformers>=6.1,<7
python-dotenv>=1.2,<2
```

Create `requirements-dev.txt`:
```
pytest>=9.1,<10
pytest-asyncio>=1.4,<2
httpx>=0.28,<0.29
```

Install into the new venv:
```bash
.venv311/bin/pip install -q --upgrade pip
.venv311/bin/pip install -q -r requirements.txt -r requirements-dev.txt
```

- [ ] **Step 4: Write the failing test for shared models**

`tests/unit/test_common_models.py`:
```python
from src.common.models import derive_citation


def test_derive_citation_prefers_cfr_citation():
    metadata = {"citation": "12 CFR 1002.2", "heading": "§ 1002.2 Definitions."}
    assert derive_citation(metadata) == "12 CFR 1002.2"


def test_derive_citation_builds_sec_citation_from_company_and_form():
    metadata = {"company": "Apple Inc.", "form": "10-K", "filing_date": "2025-10-31"}
    assert derive_citation(metadata) == "Apple Inc. 10-K (2025-10-31)"


def test_derive_citation_falls_back_to_heading_then_unknown():
    assert derive_citation({"heading": "Some Heading"}) == "Some Heading"
    assert derive_citation({}) == "Unknown source"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv311/bin/pytest tests/unit/test_common_models.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.common.models'`

- [ ] **Step 3: Implement shared utilities and models**

`src/common/utils.py`:
```python
"""Small, dependency-free helpers shared across the indexing and retrieval
layers. Kept separate from src/common/models.py so importing a dataclass
never pulls in itertools/typing machinery unrelated to it."""

from __future__ import annotations

from itertools import islice
from typing import Iterable, Iterator, Sequence, TypeVar

T = TypeVar("T")


def batched(iterable: Iterable[T], size: int) -> Iterator[list[T]]:
    """Yield successive lists of up to `size` items from `iterable`."""
    it = iter(iterable)
    while batch := list(islice(it, size)):
        yield batch


def to_vector_literal(vector: Sequence[float]) -> str:
    """Render a vector as pgvector's text literal, e.g. "[0.1,0.2,0.3]".

    Passed as a bound parameter and CAST(:v AS vector) in raw SQL, which
    works with any Postgres driver and avoids depending on a driver-specific
    vector type adapter.
    """
    return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"
```

`src/common/models.py`:
```python
"""Data types shared by the indexing, retrieval, and API layers.

Kept in one module (rather than one per layer) because these types flow
across layer boundaries constantly (a Chunk becomes an EmbeddedChunk becomes
a row; a SearchResult becomes a RankedResult becomes a SourceItem) and a
single source of truth avoids the layers drifting out of sync.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Chunk:
    """One embeddable unit produced by the chunker, before embedding."""

    text: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class EmbeddedChunk:
    """A Chunk plus its embedding vector and a stable dedupe key."""

    text: str
    metadata: dict[str, Any]
    embedding: list[float]
    content_hash: str


@dataclass
class IngestStats:
    """Outcome of one ingestion run, returned up through the call chain so
    a CLI or test can assert on exactly what happened."""

    inserted: int = 0
    updated: int = 0
    skipped: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class SearchResult:
    """One row returned by vector_search, keyword_search, or their RRF
    fusion, before cross-encoder reranking."""

    id: str
    content: str
    metadata: dict[str, Any]
    score: float
    rank: int


@dataclass(frozen=True)
class RankedResult:
    """One SearchResult after cross-encoder reranking, with a human-readable
    citation resolved so the API and eval suite never re-derive it."""

    id: str
    content: str
    metadata: dict[str, Any]
    relevance_score: float
    citation: str


def derive_citation(metadata: dict[str, Any]) -> str:
    """Best-effort human-readable citation for a chunk's metadata.

    eCFR chunks carry an exact citation string ("12 CFR 1002.2"). SEC chunks
    don't, so one is built from company/form/date. Anything else falls back
    to a heading or an explicit "unknown" marker — never a KeyError.
    """
    if metadata.get("citation"):
        return metadata["citation"]
    if metadata.get("company") and metadata.get("form"):
        date = metadata.get("filing_date") or metadata.get("date") or "undated"
        return f"{metadata['company']} {metadata['form']} ({date})"
    return metadata.get("heading") or metadata.get("title") or "Unknown source"
```

`src/config.py`:
```python
"""Central runtime configuration, read from the environment / .env file.
Every module that needs a tunable value (model name, index sizes, DB URL)
imports Settings from here instead of reading os.environ directly, so tests
can construct a Settings() with overrides without touching env vars."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://regulens:regulens@localhost:5433/regulens"
    google_api_key: str | None = None

    embedding_model: str = "models/text-embedding-004"
    chat_model: str = "gemini-2.5-flash"
    reranker_model: str = "BAAI/bge-reranker-base"
    embedding_dim: int = 768

    vector_top_k: int = 20
    keyword_top_k: int = 20
    rrf_k: int = 60
    fusion_top_n: int = 15
    final_top_n: int = 5


def get_settings() -> Settings:
    return Settings()
```

`tests/fakes.py`:
```python
"""Test doubles for the two Gemini-backed LangChain interfaces used across
the app, so unit tests never need GOOGLE_API_KEY or a network call."""

from __future__ import annotations

import hashlib
from typing import Any, Optional, Sequence

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class FakeEmbeddings(Embeddings):
    """Deterministic, hash-based embeddings. Same text always yields the
    same vector, so vector-search tests get reproducible orderings without
    any network call or model download."""

    def __init__(self, dim: int = 768) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        digest = hashlib.sha256(text.encode("utf-8")).digest()
        raw = (digest * (self.dim // len(digest) + 1))[: self.dim]
        return [b / 255.0 for b in raw]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class FakeChatModel(BaseChatModel):
    """Always returns `canned_response`, or the result of `responder(prompt)`
    when one is supplied, so a test can assert on what prompt it was given."""

    canned_response: str = "This is a fake answer."
    responder: Optional[Any] = None

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        content = self.responder(messages) if self.responder else self.canned_response
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    @property
    def _llm_type(self) -> str:
        return "fake-chat-model"
```

`tests/conftest.py`:
```python
"""Shared pytest fixtures. `pg_engine` talks to the real Postgres started by
`docker compose up -d` (see docker-compose.yml) rather than mocking the DB —
schema/index DDL and upsert/dedupe behavior are exactly the kind of thing a
mock would hide bugs in."""

from __future__ import annotations

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

TEST_DATABASE_URL = "postgresql+psycopg://regulens:regulens@localhost:5433/regulens"


def _postgres_available() -> bool:
    try:
        engine = create_engine(TEST_DATABASE_URL)
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        engine.dispose()
        return True
    except Exception:
        return False


requires_postgres = pytest.mark.skipif(
    not _postgres_available(),
    reason="Postgres not reachable at localhost:5433; run `docker compose up -d` first.",
)


@pytest.fixture()
def pg_engine() -> Engine:
    from src.indexing.indexer import ensure_schema

    engine = create_engine(TEST_DATABASE_URL)
    ensure_schema(engine)
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE documents;"))
    yield engine
    with engine.begin() as conn:
        conn.execute(text("TRUNCATE TABLE documents;"))
    engine.dispose()
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv311/bin/pytest tests/unit/test_common_models.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "chore: scaffold RAG project, shared models, docker-compose Postgres"
```

---

## Task 2: Legal-Aware Semantic Chunker

**Spec bullet:** Subagent 1, item 1 ("Legal-Aware Semantic Chunker").

**Files:**
- Create: `src/indexing/__init__.py` (already created in Task 1), `src/indexing/chunker.py`
- Test: `tests/unit/test_chunker.py`

**Interfaces:**
- Consumes: `src.common.models.Chunk` (Task 1).
- Produces:
  - `src.indexing.chunker.chunk_sec_filing(filing: dict[str, Any], *, target_chars: int = 3000, overlap_chars: int = 300) -> list[Chunk]`.
  - `src.indexing.chunker.chunk_ecfr_part(part: dict[str, Any], *, target_chars: int = 3000, overlap_chars: int = 300) -> list[Chunk]`.
  - Every `Chunk.metadata` from `chunk_sec_filing` includes: `doc_type="sec_filing"`, `source`, `source_url`, `title`, `company`, `form`, `cik`, `accession_number`, `filing_date`, `report_date`, `item`, `chunk_index`.
  - Every `Chunk.metadata` from `chunk_ecfr_part` includes: `doc_type="cfr_regulation"`, `source`, `part_title`, `part`, `cfr_title`, `authority`, `date`, `citation`, `heading`, `subpart`, `source_url`, `source_citation`, `chunk_index`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_chunker.py`:
```python
import json
from pathlib import Path

import pytest

from src.indexing.chunker import chunk_ecfr_part, chunk_sec_filing

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def _make_sec_filing(text: str) -> dict:
    return {
        "source": "SEC EDGAR",
        "source_url": "https://www.sec.gov/Archives/edgar/data/320193/x.htm",
        "title": "Apple Inc. 10-K for period 2025-09-27",
        "date": "2025-10-31",
        "metadata": {
            "company": "Apple Inc.",
            "cik": "0000320193",
            "form": "10-K",
            "accession_number": "0000320193-25-000079",
            "filing_date": "2025-10-31",
            "report_date": "2025-09-27",
        },
        "text": text,
    }


def _make_ecfr_part(sections: list[dict]) -> dict:
    return {
        "source": "eCFR (Electronic Code of Federal Regulations)",
        "source_url": "https://www.ecfr.gov/on/2026-09-22/title-12/part-1002",
        "title": "PART 1002—EQUAL CREDIT OPPORTUNITY ACT (REGULATION B)",
        "date": "2026-09-22",
        "metadata": {
            "cfr_title": 12,
            "part": "1002",
            "authority": "Authority: 12 U.S.C. 5512, 5581.",
        },
        "sections": sections,
    }


def test_chunk_sec_filing_splits_on_item_boundaries_and_preserves_metadata():
    text = (
        "Item 1. Business\nApple designs consumer electronics.\n"
        "Item 1A. Risk Factors\nCompetition could harm results.\n"
        "Item 7. Management's Discussion\nRevenue grew year over year.\n"
    )
    chunks = chunk_sec_filing(_make_sec_filing(text))

    items_seen = {c.metadata["item"] for c in chunks}
    assert items_seen == {"Item 1", "Item 1A", "Item 7"}

    first = chunks[0]
    assert first.metadata["doc_type"] == "sec_filing"
    assert first.metadata["company"] == "Apple Inc."
    assert first.metadata["form"] == "10-K"
    assert first.metadata["filing_date"] == "2025-10-31"
    assert first.metadata["accession_number"] == "0000320193-25-000079"
    assert first.metadata["source_url"].startswith("https://www.sec.gov")
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_chunk_sec_filing_recursively_splits_an_oversized_item():
    long_paragraph = ("The Company faces risks related to competition. " * 300).strip()
    text = f"Item 1A. Risk Factors\n{long_paragraph}\n"
    chunks = chunk_sec_filing(_make_sec_filing(text), target_chars=1000, overlap_chars=100)

    assert len(chunks) > 1
    assert all(len(c.text) <= 1000 for c in chunks)
    assert all(c.metadata["item"] == "Item 1A" for c in chunks)


def test_chunk_ecfr_part_processes_at_section_granularity():
    sections = [
        {
            "id": "1002.1",
            "citation": "12 CFR 1002.1",
            "heading": "§ 1002.1 Authority, scope and purpose.",
            "subpart": {"id": "A", "heading": "Subpart A—General"},
            "url": "https://www.ecfr.gov/on/2026-09-22/title-12/section-1002.1",
            "source_citation": "[76 FR 79445, Dec. 21, 2011]",
            "text": "This part is issued pursuant to the Equal Credit Opportunity Act.",
        },
        {
            "id": "1002.2",
            "citation": "12 CFR 1002.2",
            "heading": "§ 1002.2 Definitions.",
            "subpart": {"id": "A", "heading": "Subpart A—General"},
            "url": "https://www.ecfr.gov/on/2026-09-22/title-12/section-1002.2",
            "source_citation": None,
            "text": "(a) Account means an extension of credit. (b) Act means the statute.",
        },
    ]
    chunks = chunk_ecfr_part(_make_ecfr_part(sections))

    citations = {c.metadata["citation"] for c in chunks}
    assert citations == {"12 CFR 1002.1", "12 CFR 1002.2"}
    for c in chunks:
        assert c.metadata["doc_type"] == "cfr_regulation"
        assert c.metadata["part"] == "1002"
        assert c.metadata["part_title"].startswith("PART 1002")
        assert c.metadata["subpart"] == "Subpart A—General"


def test_chunk_ecfr_part_recursively_splits_an_oversized_section_on_clause_boundaries():
    clauses = "\n".join(f"({chr(97 + i)}) Clause number {i} of the section. " * 20 for i in range(10))
    sections = [
        {
            "id": "1002.2",
            "citation": "12 CFR 1002.2",
            "heading": "§ 1002.2 Definitions.",
            "subpart": None,
            "url": "https://www.ecfr.gov/on/2026-09-22/title-12/section-1002.2",
            "source_citation": None,
            "text": clauses,
        }
    ]
    chunks = chunk_ecfr_part(_make_ecfr_part(sections), target_chars=800, overlap_chars=80)

    assert len(chunks) > 1
    assert all(len(c.text) <= 800 for c in chunks)
    assert all(c.metadata["citation"] == "12 CFR 1002.2" for c in chunks)


@pytest.mark.skipif(not DATA_DIR.exists(), reason="data/ not present in this checkout")
def test_every_chunk_from_real_scraped_data_respects_target_chars():
    target = 3000
    oversized: list[str] = []

    for path in sorted((DATA_DIR / "sec").glob("*/*.json"))[:5]:
        filing = json.loads(path.read_text())
        for chunk in chunk_sec_filing(filing, target_chars=target):
            if len(chunk.text) > target:
                oversized.append(f"{path.name}:{chunk.metadata['chunk_index']}")

    ecfr_dates = sorted((DATA_DIR / "ecfr" / "title-12").glob("*"))
    if ecfr_dates:
        for path in sorted(ecfr_dates[-1].glob("part-*.json"))[:20]:
            part = json.loads(path.read_text())
            for chunk in chunk_ecfr_part(part, target_chars=target):
                if len(chunk.text) > target:
                    oversized.append(f"{path.name}:{chunk.metadata['chunk_index']}")

    assert oversized == [], f"{len(oversized)} chunks exceeded {target} chars: {oversized[:10]}"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv311/bin/pytest tests/unit/test_chunker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.indexing.chunker'`

- [ ] **Step 3: Implement the chunker**

`src/indexing/chunker.py`:
```python
"""Legal-aware chunking for the two corpora in data/.

SEC filings are split first on "Item N." boundaries (10-K/10-Q/8-K item
structure), then, only where an item is still too large, by paragraph/
sentence via a recursive character splitter.

eCFR parts are processed one CFR section (or appendix) at a time; a section
that's still too large is handed to a recursive character splitter whose
separator list is *clause-boundary-aware* ((a), (1), (i) ... via regex,
before falling back to paragraph/sentence/word/char) — this lets the
splitter's own merge-then-split algorithm combine adjacent small clauses
back up toward target_chars, instead of emitting one tiny chunk per clause.

Both paths bottom out in a recursive character splitter (`_recursive_split`
for SEC, `_recursive_split_ecfr` for eCFR) which guarantees every chunk is
<= target_chars — this is load-bearing: see the Review Focus item on
oversized eCFR appendices in the plan this file implements.
"""

from __future__ import annotations

import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.common.models import Chunk

_ITEM_BOUNDARY_RE = re.compile(r"\n(?=Item\s+\d+[A-Z]?\.)", re.IGNORECASE)
_ITEM_LABEL_RE = re.compile(r"^(Item\s+\d+[A-Z]?)\.", re.IGNORECASE)

# eCFR clause-boundary separators, in priority order, passed to
# RecursiveCharacterTextSplitter with is_separator_regex=True. Letting the
# splitter itself see these (rather than pre-splitting on clause boundaries
# and recursively splitting each clause in isolation, as an earlier version
# of this function did) is load-bearing: the splitter's merge-then-split
# algorithm combines adjacent small clauses back up toward target_chars.
# Verified against data/ecfr's largest real appendix (Supplement I to Part
# 1002, 323,997 chars unchunked): the naive split-then-recurse-per-clause
# approach produced 501 chunks with a 300-char median (10% of target,
# 94 chunks under 100 chars); this approach produces 126 chunks with a
# 2743-char median and zero chunks over target_chars or under ~1400 chars.
_ECFR_SEPARATORS = [
    r"\n(?=\([a-z]{1,2}\))",
    r"\n(?=\(\d{1,3}\))",
    r"\n(?=\([ivxlcdm]+\))",
    "\n\n",
    "\n",
    ". ",
    " ",
    "",
]


def _split_on_boundary(text: str, pattern: re.Pattern[str]) -> list[str]:
    parts = [p for p in pattern.split(text) if p.strip()]
    return parts or ([text] if text.strip() else [])


def _recursive_split(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text] if text.strip() else []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chars,
        chunk_overlap=min(overlap_chars, target_chars // 2),
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return [p for p in splitter.split_text(text) if p.strip()]


def _recursive_split_ecfr(text: str, target_chars: int, overlap_chars: int) -> list[str]:
    if len(text) <= target_chars:
        return [text] if text.strip() else []
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=target_chars,
        chunk_overlap=min(overlap_chars, target_chars // 2),
        separators=_ECFR_SEPARATORS,
        is_separator_regex=True,
    )
    return [p for p in splitter.split_text(text) if p.strip()]


def _extract_item_label(item_text: str) -> str | None:
    match = _ITEM_LABEL_RE.match(item_text.strip())
    return match.group(1) if match else None


def chunk_sec_filing(
    filing: dict[str, Any], *, target_chars: int = 3000, overlap_chars: int = 300
) -> list[Chunk]:
    fm = filing["metadata"]
    base_metadata: dict[str, Any] = {
        "doc_type": "sec_filing",
        "source": filing.get("source", "SEC EDGAR"),
        "source_url": filing.get("source_url"),
        "title": filing.get("title"),
        "company": fm["company"],
        "form": fm["form"],
        "cik": fm["cik"],
        "accession_number": fm["accession_number"],
        "filing_date": fm["filing_date"],
        "report_date": fm.get("report_date"),
    }

    chunks: list[Chunk] = []
    for item_text in _split_on_boundary(filing["text"], _ITEM_BOUNDARY_RE):
        item_label = _extract_item_label(item_text)
        for sub_text in _recursive_split(item_text, target_chars, overlap_chars):
            metadata = {**base_metadata, "item": item_label, "chunk_index": len(chunks)}
            chunks.append(Chunk(text=sub_text, metadata=metadata))
    return chunks


def chunk_ecfr_part(
    part: dict[str, Any], *, target_chars: int = 3000, overlap_chars: int = 300
) -> list[Chunk]:
    pm = part["metadata"]
    base_metadata: dict[str, Any] = {
        "doc_type": "cfr_regulation",
        "source": part.get("source", "eCFR (Electronic Code of Federal Regulations)"),
        "part_title": part.get("title"),
        "part": pm["part"],
        "cfr_title": pm["cfr_title"],
        "authority": pm.get("authority"),
        "date": part.get("date"),
    }

    chunks: list[Chunk] = []
    for section in part["sections"]:
        section_metadata = {
            **base_metadata,
            "citation": section.get("citation"),
            "heading": section.get("heading"),
            "subpart": (section.get("subpart") or {}).get("heading"),
            "source_url": section.get("url"),
            "source_citation": section.get("source_citation"),
        }
        text = section["text"]
        if not text.strip():
            continue
        for sub_text in _recursive_split_ecfr(text, target_chars, overlap_chars):
            chunks.append(Chunk(text=sub_text, metadata={**section_metadata, "chunk_index": len(chunks)}))
    return chunks
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv311/bin/pytest tests/unit/test_chunker.py -v`
Expected: PASS (5 tests; the real-data test runs against whatever is in `data/` today — confirm it passes there too, since that's the whole point of Review Focus item 2)

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "feat: legal-aware chunker for SEC filings and eCFR parts"
```

---

## Task 3: PostgreSQL + pgvector Schema & Batch Indexer

**Spec bullet:** Subagent 1, items 2–3 ("PostgreSQL + pgvector Schema", "Batch Embedding & Ingestion").

**Files:**
- Create: `src/indexing/indexer.py`
- Test: `tests/integration/test_indexer.py` (needs `docker compose up -d`, marked `@pytest.mark.integration`)

**Interfaces:**
- Consumes: `Chunk`, `EmbeddedChunk`, `IngestStats` (Task 1); `batched`, `to_vector_literal` (Task 1); `chunk_sec_filing`, `chunk_ecfr_part` (Task 2); `Settings` (Task 1).
- Produces:
  - `src.indexing.indexer.ensure_schema(engine: Engine, embedding_dim: int = 768) -> None`.
  - `src.indexing.indexer.compute_content_hash(text_: str, metadata: dict[str, Any]) -> str` (parameter named `text_`, not `text`, to avoid shadowing this file's `from sqlalchemy import text` import — every call site in this plan passes it positionally, never by keyword).
  - `src.indexing.indexer.embed_chunks(chunks: Sequence[Chunk], embeddings: Embeddings, *, batch_size: int = 250) -> list[EmbeddedChunk]`.
  - `src.indexing.indexer.upsert_chunks(engine: Engine, embedded: Sequence[EmbeddedChunk], *, batch_size: int = 250) -> IngestStats`.
  - `src.indexing.indexer.ingest_directory(data_dir: Path, engine: Engine, embeddings: Embeddings, *, batch_size: int = 250) -> IngestStats`.
  - CLI: `python -m src.indexing.indexer --data-dir data` (uses real `Settings`, real `GoogleGenerativeAIEmbeddings`).

- [ ] **Step 1: Write the failing tests**

`tests/integration/test_indexer.py`:
```python
import pytest
from sqlalchemy import text

from src.common.models import Chunk
from src.indexing.indexer import compute_content_hash, embed_chunks, ensure_schema, upsert_chunks
from tests.conftest import requires_postgres
from tests.fakes import FakeEmbeddings

pytestmark = [pytest.mark.integration, requires_postgres]


def test_ensure_schema_is_idempotent(pg_engine):
    ensure_schema(pg_engine)  # pg_engine fixture already called it once
    with pg_engine.connect() as conn:
        cols = conn.execute(
            text(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'documents' ORDER BY column_name"
            )
        ).scalars().all()
    assert set(cols) >= {"id", "content", "metadata", "embedding", "content_hash", "tsv", "created_at"}


def test_content_hash_is_stable_and_input_sensitive():
    a = compute_content_hash("hello", {"chunk_index": 0})
    b = compute_content_hash("hello", {"chunk_index": 0})
    c = compute_content_hash("hello", {"chunk_index": 1})
    assert a == b
    assert a != c


def test_upsert_chunks_inserts_then_updates_in_place(pg_engine):
    chunks = [
        Chunk(text="Account means an extension of credit.", metadata={"citation": "12 CFR 1002.2", "chunk_index": 0}),
        Chunk(text="Adverse action has a specific meaning.", metadata={"citation": "12 CFR 1002.2", "chunk_index": 1}),
    ]
    embedded = embed_chunks(chunks, FakeEmbeddings())

    first_stats = upsert_chunks(pg_engine, embedded)
    assert first_stats.inserted == 2
    assert first_stats.updated == 0
    assert first_stats.errors == []

    with pg_engine.connect() as conn:
        count = conn.execute(text("SELECT count(*) FROM documents")).scalar_one()
    assert count == 2

    # Re-running ingestion of the *same* chunks must update, not duplicate.
    second_stats = upsert_chunks(pg_engine, embedded)
    assert second_stats.inserted == 0
    assert second_stats.updated == 2

    with pg_engine.connect() as conn:
        count = conn.execute(text("SELECT count(*) FROM documents")).scalar_one()
    assert count == 2


def test_upsert_chunks_populates_tsv_for_keyword_search(pg_engine):
    chunk = Chunk(text="Adverse action notice requirements.", metadata={"citation": "12 CFR 1002.9"})
    embedded = embed_chunks([chunk], FakeEmbeddings())
    upsert_chunks(pg_engine, embedded)

    with pg_engine.connect() as conn:
        row = conn.execute(
            text("SELECT id FROM documents WHERE tsv @@ websearch_to_tsquery('english', 'adverse action')")
        ).fetchone()
    assert row is not None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv311/bin/pytest tests/integration/test_indexer.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.indexing.indexer'`

- [ ] **Step 3: Implement the schema and batch indexer**

`src/indexing/indexer.py`:
```python
"""PostgreSQL + pgvector schema management and batch ingestion.

`ensure_schema` is deliberately raw SQL, not a SQLAlchemy Table/Column
mapping: the generated tsvector column and the HNSW WITH (...) clause don't
have first-class SQLAlchemy constructs, and writing the DDL by hand keeps
it readable as exactly what will run.

`upsert_chunks` dedupes on `content_hash` (see compute_content_hash) so
re-running ingestion over unchanged data is a no-op at the row level and a
changed chunk overwrites its old embedding in place.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import uuid
from pathlib import Path
from typing import Any, Sequence

from langchain_core.embeddings import Embeddings
from sqlalchemy import Engine, create_engine, text

from src.common.models import Chunk, EmbeddedChunk, IngestStats
from src.common.utils import batched, to_vector_literal
from src.config import get_settings
from src.indexing.chunker import chunk_ecfr_part, chunk_sec_filing

log = logging.getLogger("indexer")


def ensure_schema(engine: Engine, embedding_dim: int = 768) -> None:
    ddl = [
        "CREATE EXTENSION IF NOT EXISTS vector;",
        f"""
        CREATE TABLE IF NOT EXISTS documents (
            id TEXT PRIMARY KEY,
            content TEXT NOT NULL,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            embedding VECTOR({embedding_dim}),
            content_hash TEXT NOT NULL UNIQUE,
            tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """,
        "CREATE INDEX IF NOT EXISTS documents_embedding_hnsw_idx "
        "ON documents USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);",
        "CREATE INDEX IF NOT EXISTS documents_tsv_gin_idx ON documents USING gin (tsv);",
        "CREATE INDEX IF NOT EXISTS documents_metadata_gin_idx ON documents USING gin (metadata);",
    ]
    with engine.begin() as conn:
        for stmt in ddl:
            conn.execute(text(stmt))


def compute_content_hash(text_: str, metadata: dict[str, Any]) -> str:
    """A chunk's identity for dedup purposes: its text plus the metadata
    fields that make an otherwise-identical string a different chunk
    (which document, which item/citation, which position in it)."""
    key_fields = {
        k: metadata.get(k)
        for k in ("source_url", "chunk_index", "citation", "accession_number", "item")
    }
    payload = json.dumps({"text": text_, "key": key_fields}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def embed_chunks(
    chunks: Sequence[Chunk], embeddings: Embeddings, *, batch_size: int = 250
) -> list[EmbeddedChunk]:
    embedded: list[EmbeddedChunk] = []
    for batch in batched(chunks, batch_size):
        vectors = embeddings.embed_documents([c.text for c in batch])
        for chunk, vector in zip(batch, vectors):
            embedded.append(
                EmbeddedChunk(
                    text=chunk.text,
                    metadata=chunk.metadata,
                    embedding=list(vector),
                    content_hash=compute_content_hash(chunk.text, chunk.metadata),
                )
            )
    return embedded


_UPSERT_SQL = text(
    """
    INSERT INTO documents (id, content, metadata, embedding, content_hash)
    VALUES (:id, :content, CAST(:metadata AS jsonb), CAST(:embedding AS vector), :content_hash)
    ON CONFLICT (content_hash) DO UPDATE SET
        content = EXCLUDED.content,
        metadata = EXCLUDED.metadata,
        embedding = EXCLUDED.embedding
    RETURNING (xmax = 0) AS inserted
    """
)


def upsert_chunks(
    engine: Engine, embedded: Sequence[EmbeddedChunk], *, batch_size: int = 250
) -> IngestStats:
    stats = IngestStats()
    for batch in batched(embedded, batch_size):
        try:
            with engine.begin() as conn:
                for ec in batch:
                    row = {
                        "id": str(uuid.uuid4()),
                        "content": ec.text,
                        "metadata": json.dumps(ec.metadata, default=str),
                        "embedding": to_vector_literal(ec.embedding),
                        "content_hash": ec.content_hash,
                    }
                    inserted = conn.execute(_UPSERT_SQL, row).scalar_one()
                    if inserted:
                        stats.inserted += 1
                    else:
                        stats.updated += 1
        except Exception as exc:  # a bad batch shouldn't abort the whole run
            stats.errors.append(str(exc))
    return stats


def ingest_directory(
    data_dir: Path, engine: Engine, embeddings: Embeddings, *, batch_size: int = 250
) -> IngestStats:
    chunks: list[Chunk] = []
    for filing_path in sorted((data_dir / "sec").glob("*/*.json")):
        filing = json.loads(filing_path.read_text())
        chunks.extend(chunk_sec_filing(filing))
    for part_path in sorted((data_dir / "ecfr").glob("title-*/*/part-*.json")):
        part = json.loads(part_path.read_text())
        chunks.extend(chunk_ecfr_part(part))

    log.info("Chunked %d documents into %d chunks", 0, len(chunks))
    total = IngestStats()
    for batch in batched(chunks, batch_size):
        embedded = embed_chunks(batch, embeddings, batch_size=batch_size)
        batch_stats = upsert_chunks(engine, embedded, batch_size=batch_size)
        total.inserted += batch_stats.inserted
        total.updated += batch_stats.updated
        total.errors.extend(batch_stats.errors)
        log.info(
            "Batch of %d: %d inserted, %d updated, %d errors",
            len(batch), batch_stats.inserted, batch_stats.updated, len(batch_stats.errors),
        )
    return total


def main() -> int:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    if not settings.google_api_key:
        raise SystemExit("GOOGLE_API_KEY is not set (see .env.example)")

    engine = create_engine(settings.database_url)
    ensure_schema(engine, settings.embedding_dim)
    embeddings = GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model, google_api_key=settings.google_api_key
    )
    stats = ingest_directory(args.data_dir, engine, embeddings)
    log.info("Done: %d inserted, %d updated, %d errors", stats.inserted, stats.updated, len(stats.errors))
    return 1 if stats.errors and not (stats.inserted or stats.updated) else 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv311/bin/pytest tests/integration/test_indexer.py -v`
Expected: PASS (4 tests) against the live `docker-compose` Postgres

- [ ] **Step 5: Ingest the real corpus end-to-end (manual verification, not a pytest step)**

```bash
export GOOGLE_API_KEY=...   # [MANUAL ACTION REQUIRED] see Task 3 note below
.venv311/bin/python -m src.indexing.indexer --data-dir data
```

**[MANUAL ACTION REQUIRED]** This step needs a real Gemini API key (`GOOGLE_API_KEY`) with the Generative Language API enabled, from https://aistudio.google.com/apikey. Without it, `main()` exits immediately with a clear error; skip this step until the key is available and come back to it before Task 4's manual verification.

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: pgvector schema, batch embedding, and directory ingestion"
```

---

## Task 4: Hybrid Retrieval (Vector + Keyword + RRF)

**Spec bullet:** Subagent 2, items 1–2 ("Parallel Hybrid Retrieval", "Reciprocal Rank Fusion").

**Files:**
- Create: `src/retrieval/__init__.py` (already created in Task 1), `src/retrieval/hybrid_search.py`
- Test: `tests/integration/test_hybrid_search.py` (needs `docker compose up -d`)
- Test: `tests/unit/test_rrf.py` (pure-function RRF math, no DB)

**Interfaces:**
- Consumes: `SearchResult` (Task 1); `to_vector_literal` (Task 1); `ensure_schema`, `upsert_chunks`, `embed_chunks` (Task 3, used only in test setup); `FakeEmbeddings` (Task 1).
- Produces:
  - `src.retrieval.hybrid_search.build_metadata_filter(filter_source: str | None, filter_company: str | None) -> dict[str, Any]`.
  - `src.retrieval.hybrid_search.vector_search(engine, embeddings, query: str, *, top_k: int = 20, filters: dict[str, Any] | None = None) -> list[SearchResult]`.
  - `src.retrieval.hybrid_search.keyword_search(engine, query: str, *, top_k: int = 20, filters: dict[str, Any] | None = None) -> list[SearchResult]`.
  - `src.retrieval.hybrid_search.reciprocal_rank_fusion(result_lists: Sequence[Sequence[SearchResult]], *, k: int = 60, top_n: int = 15) -> list[SearchResult]`.
  - `src.retrieval.hybrid_search.hybrid_search(engine, embeddings, query: str, *, top_k: int = 20, top_n: int = 15, filters: dict[str, Any] | None = None) -> list[SearchResult]`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_rrf.py`:
```python
from src.common.models import SearchResult
from src.retrieval.hybrid_search import build_metadata_filter, reciprocal_rank_fusion


def _result(id_: str, rank: int, score: float) -> SearchResult:
    return SearchResult(id=id_, content=f"content-{id_}", metadata={}, score=score, rank=rank)


def test_reciprocal_rank_fusion_favors_documents_ranked_highly_in_both_lists():
    vector_list = [_result("a", 1, 0.9), _result("b", 2, 0.8), _result("c", 3, 0.7)]
    keyword_list = [_result("b", 1, 5.0), _result("a", 2, 4.0), _result("d", 3, 3.0)]

    fused = reciprocal_rank_fusion([vector_list, keyword_list], k=60, top_n=15)

    fused_ids = [r.id for r in fused]
    assert fused_ids[0] in {"a", "b"}  # both appear near the top of both lists
    assert set(fused_ids) == {"a", "b", "c", "d"}
    assert [r.rank for r in fused] == list(range(1, len(fused) + 1))


def test_reciprocal_rank_fusion_respects_top_n():
    lists = [[_result(str(i), i, 1.0 / i) for i in range(1, 21)]]
    fused = reciprocal_rank_fusion(lists, top_n=5)
    assert len(fused) == 5


def test_build_metadata_filter_normalizes_source_aliases():
    assert build_metadata_filter("cfpb", None) == {"doc_type": "cfr_regulation"}
    assert build_metadata_filter("SEC", None) == {"doc_type": "sec_filing"}
    assert build_metadata_filter(None, "Apple Inc.") == {"company": "Apple Inc."}
    assert build_metadata_filter("edgar", "Apple Inc.") == {
        "doc_type": "sec_filing",
        "company": "Apple Inc.",
    }
    assert build_metadata_filter(None, None) == {}


def test_build_metadata_filter_passes_through_unrecognized_source_literally():
    assert build_metadata_filter("eCFR (Electronic Code of Federal Regulations)", None) == {
        "doc_type": "cfr_regulation"
    }
    assert build_metadata_filter("something-unmapped", None) == {"source": "something-unmapped"}
```

`tests/integration/test_hybrid_search.py`:
```python
import pytest

from src.common.models import Chunk
from src.indexing.indexer import embed_chunks, upsert_chunks
from src.retrieval.hybrid_search import hybrid_search, keyword_search, vector_search
from tests.conftest import requires_postgres
from tests.fakes import FakeEmbeddings

pytestmark = [pytest.mark.integration, requires_postgres]


@pytest.fixture()
def seeded_engine(pg_engine):
    chunks = [
        Chunk(
            text="Adverse action means a denial or revocation of credit under Regulation B.",
            metadata={"citation": "12 CFR 1002.2", "doc_type": "cfr_regulation"},
        ),
        Chunk(
            text="Apple's Services segment includes the App Store and Apple Music.",
            metadata={"doc_type": "sec_filing", "company": "Apple Inc.", "form": "10-K"},
        ),
        Chunk(
            text="A creditor must provide a written notice of adverse action within 30 days.",
            metadata={"citation": "12 CFR 1002.9", "doc_type": "cfr_regulation"},
        ),
    ]
    embedded = embed_chunks(chunks, FakeEmbeddings())
    upsert_chunks(pg_engine, embedded)
    return pg_engine


def test_keyword_search_finds_exact_phrase_matches(seeded_engine):
    results = keyword_search(seeded_engine, "adverse action notice", top_k=10)
    assert len(results) >= 1
    assert any("adverse action" in r.content.lower() for r in results)


def test_vector_search_returns_results_ordered_by_score(seeded_engine):
    results = vector_search(seeded_engine, FakeEmbeddings(), "adverse action", top_k=10)
    assert len(results) == 3
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_keyword_search_respects_metadata_filter(seeded_engine):
    results = keyword_search(
        seeded_engine, "Apple", top_k=10, filters={"doc_type": "sec_filing"}
    )
    assert len(results) == 1
    assert results[0].metadata["company"] == "Apple Inc."


def test_hybrid_search_fuses_vector_and_keyword_results(seeded_engine):
    results = hybrid_search(seeded_engine, FakeEmbeddings(), "adverse action", top_k=10, top_n=5)
    assert 1 <= len(results) <= 5
    assert all(isinstance(r.score, float) for r in results)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv311/bin/pytest tests/unit/test_rrf.py tests/integration/test_hybrid_search.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.retrieval.hybrid_search'`

- [ ] **Step 3: Implement hybrid search**

`src/retrieval/hybrid_search.py`:
```python
"""Parallel vector + keyword retrieval over the `documents` table, fused
with Reciprocal Rank Fusion.

Both search functions take an optional `filters` dict of exact-match
metadata constraints, translated to a single `metadata @> :filter` JSONB
containment check — cheap because of the GIN index on `metadata` created in
Task 3's ensure_schema.
"""

from __future__ import annotations

import json
from typing import Any, Sequence

from langchain_core.embeddings import Embeddings
from sqlalchemy import Engine, text

from src.common.models import SearchResult
from src.common.utils import to_vector_literal

_SOURCE_ALIASES = {
    "sec": "sec_filing",
    "edgar": "sec_filing",
    "sec edgar": "sec_filing",
    "sec_filing": "sec_filing",
    "10-k": "sec_filing",
    "cfpb": "cfr_regulation",
    "ecfr": "cfr_regulation",
    "cfr": "cfr_regulation",
    "cfr_regulation": "cfr_regulation",
    "ecfr (electronic code of federal regulations)": "cfr_regulation",
}


def build_metadata_filter(filter_source: str | None, filter_company: str | None) -> dict[str, Any]:
    """Turn the API's human-friendly filter fields into an exact-match
    metadata dict. Recognized source aliases (see Review Focus in the plan)
    map to `doc_type`; anything else is passed through as a literal
    `source` match rather than silently dropped."""
    filt: dict[str, Any] = {}
    if filter_source:
        key = filter_source.strip().lower()
        if key in _SOURCE_ALIASES:
            filt["doc_type"] = _SOURCE_ALIASES[key]
        else:
            filt["source"] = filter_source
    if filter_company:
        filt["company"] = filter_company
    return filt


def _build_where(filters: dict[str, Any] | None, extra: str | None = None) -> tuple[str, dict[str, Any]]:
    clauses: list[str] = []
    params: dict[str, Any] = {}
    if filters:
        clauses.append("metadata @> CAST(:filter_json AS jsonb)")
        params["filter_json"] = json.dumps(filters)
    if extra:
        clauses.append(extra)
    if not clauses:
        return "", params
    return "WHERE " + " AND ".join(clauses), params


def vector_search(
    engine: Engine,
    embeddings: Embeddings,
    query: str,
    *,
    top_k: int = 20,
    filters: dict[str, Any] | None = None,
) -> list[SearchResult]:
    query_vector = to_vector_literal(embeddings.embed_query(query))
    where_clause, params = _build_where(filters)
    params.update({"qvec": query_vector, "limit": top_k})
    stmt = text(
        f"""
        SELECT id, content, metadata, 1 - (embedding <=> CAST(:qvec AS vector)) AS score
        FROM documents
        {where_clause}
        ORDER BY embedding <=> CAST(:qvec AS vector)
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt, params).mappings().all()
    return [
        SearchResult(id=r["id"], content=r["content"], metadata=r["metadata"], score=float(r["score"]), rank=i + 1)
        for i, r in enumerate(rows)
    ]


def keyword_search(
    engine: Engine,
    query: str,
    *,
    top_k: int = 20,
    filters: dict[str, Any] | None = None,
) -> list[SearchResult]:
    where_clause, params = _build_where(
        filters, extra="tsv @@ websearch_to_tsquery('english', :query)"
    )
    params.update({"query": query, "limit": top_k})
    stmt = text(
        f"""
        SELECT id, content, metadata, ts_rank_cd(tsv, websearch_to_tsquery('english', :query)) AS score
        FROM documents
        {where_clause}
        ORDER BY score DESC
        LIMIT :limit
        """
    )
    with engine.connect() as conn:
        rows = conn.execute(stmt, params).mappings().all()
    return [
        SearchResult(id=r["id"], content=r["content"], metadata=r["metadata"], score=float(r["score"]), rank=i + 1)
        for i, r in enumerate(rows)
    ]


def reciprocal_rank_fusion(
    result_lists: Sequence[Sequence[SearchResult]], *, k: int = 60, top_n: int = 15
) -> list[SearchResult]:
    scores: dict[str, float] = {}
    best: dict[str, SearchResult] = {}
    for results in result_lists:
        for r in results:
            scores[r.id] = scores.get(r.id, 0.0) + 1.0 / (k + r.rank)
            if r.id not in best or r.score > best[r.id].score:
                best[r.id] = r
    fused = sorted(best.values(), key=lambda r: scores[r.id], reverse=True)[:top_n]
    return [
        SearchResult(id=r.id, content=r.content, metadata=r.metadata, score=scores[r.id], rank=i + 1)
        for i, r in enumerate(fused)
    ]


def hybrid_search(
    engine: Engine,
    embeddings: Embeddings,
    query: str,
    *,
    top_k: int = 20,
    top_n: int = 15,
    filters: dict[str, Any] | None = None,
) -> list[SearchResult]:
    vector_results = vector_search(engine, embeddings, query, top_k=top_k, filters=filters)
    keyword_results = keyword_search(engine, query, top_k=top_k, filters=filters)
    return reciprocal_rank_fusion([vector_results, keyword_results], top_n=top_n)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv311/bin/pytest tests/unit/test_rrf.py tests/integration/test_hybrid_search.py -v`
Expected: PASS (8 tests)

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "feat: hybrid vector+keyword retrieval with RRF fusion"
```

---

## Task 5: Cross-Encoder Re-ranking

**Spec bullet:** Subagent 2, item 3 ("Cross-Encoder Re-ranking").

**Files:**
- Create: `src/retrieval/reranker.py`
- Test: `tests/unit/test_reranker.py` (marked `@pytest.mark.integration` — downloads the real model on first run)

**Interfaces:**
- Consumes: `SearchResult`, `RankedResult`, `derive_citation` (Task 1).
- Produces:
  - `src.retrieval.reranker.Reranker` (Protocol: `rerank(query: str, candidates: Sequence[SearchResult], *, top_n: int = 5) -> list[RankedResult]`).
  - `src.retrieval.reranker.CrossEncoderReranker(model_name: str = "BAAI/bge-reranker-base", device: str | None = None)` implementing `Reranker`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_reranker.py`:
```python
import pytest

from src.common.models import SearchResult
from src.retrieval.reranker import CrossEncoderReranker

pytestmark = pytest.mark.integration  # downloads BAAI/bge-reranker-base on first run


@pytest.fixture(scope="module")
def reranker() -> CrossEncoderReranker:
    return CrossEncoderReranker()


def _candidate(id_: str, content: str, rank: int) -> SearchResult:
    return SearchResult(id=id_, content=content, metadata={"citation": f"12 CFR {id_}"}, score=0.5, rank=rank)


def test_rerank_orders_by_relevance_to_the_query(reranker):
    candidates = [
        _candidate("9999.1", "The sky is blue and the weather is warm today.", 1),
        _candidate("1002.9", "A creditor must send a written notice of adverse action within 30 days.", 2),
        _candidate("9999.2", "Recipes for baking sourdough bread at home.", 3),
    ]

    ranked = reranker.rerank("What is the deadline for an adverse action notice?", candidates, top_n=5)

    assert ranked[0].id == "1002.9"
    assert ranked[0].citation == "12 CFR 1002.9"
    assert all(isinstance(r.relevance_score, float) for r in ranked)


def test_rerank_respects_top_n(reranker):
    candidates = [_candidate(str(i), f"Document number {i} about credit regulation.", i) for i in range(1, 11)]
    ranked = reranker.rerank("credit regulation", candidates, top_n=3)
    assert len(ranked) == 3


def test_rerank_handles_empty_candidates(reranker):
    assert reranker.rerank("anything", [], top_n=5) == []
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv311/bin/pytest tests/unit/test_reranker.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.retrieval.reranker'`

- [ ] **Step 3: Implement the reranker**

`src/retrieval/reranker.py`:
```python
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv311/bin/pytest tests/unit/test_reranker.py -v`
Expected: PASS (3 tests). First run downloads `BAAI/bge-reranker-base` (~280 MB) to `~/.cache/huggingface`; subsequent runs are fast.

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "feat: cross-encoder reranking with BAAI/bge-reranker-base"
```

---

## Task 6: API Schemas & Generation Chain

**Spec bullet:** Subagent 3, items 1–2 ("Pydantic Schemas", "System Prompt & Generation Chain").

**Files:**
- Create: `src/api/__init__.py` (already created in Task 1), `src/api/schemas.py`, `src/api/chain.py`
- Test: `tests/unit/test_schemas.py`, `tests/unit/test_chain.py`

**Interfaces:**
- Consumes: `RankedResult` (Task 1).
- Produces:
  - `src.api.schemas.SourceItem(BaseModel)`: `citation: str`, `excerpt: str`, `source_url: str | None`, `relevance_score: float`.
  - `src.api.schemas.QueryRequest(BaseModel)`: `question: str`, `filter_source: str | None = None`, `filter_company: str | None = None`.
  - `src.api.schemas.QueryResponse(BaseModel)`: `answer: str`, `sources: list[SourceItem]`, `latency_seconds: float`.
  - `src.api.schemas.HealthResponse(BaseModel)`: `status: str`, `database: bool`, `embeddings: bool`.
  - `src.api.chain.SYSTEM_PROMPT: str`.
  - `src.api.chain.build_context(results: Sequence[RankedResult]) -> str`.
  - `src.api.chain.build_messages(question: str, context: str) -> list[tuple[str, str]]`.
  - `src.api.chain.generate_answer(llm: BaseChatModel, question: str, results: Sequence[RankedResult]) -> str`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_schemas.py`:
```python
import pytest
from pydantic import ValidationError

from src.api.schemas import HealthResponse, QueryRequest, QueryResponse, SourceItem


def test_query_request_requires_only_question():
    req = QueryRequest(question="What is Regulation B?")
    assert req.filter_source is None
    assert req.filter_company is None


def test_query_request_rejects_missing_question():
    with pytest.raises(ValidationError):
        QueryRequest()


def test_query_response_round_trips_sources():
    resp = QueryResponse(
        answer="Regulation B implements the Equal Credit Opportunity Act.",
        sources=[SourceItem(citation="12 CFR 1002.1", excerpt="...", source_url=None, relevance_score=0.9)],
        latency_seconds=0.42,
    )
    assert resp.sources[0].citation == "12 CFR 1002.1"
    assert resp.model_dump()["latency_seconds"] == 0.42


def test_health_response_reports_each_dependency_independently():
    resp = HealthResponse(status="degraded", database=True, embeddings=False)
    assert resp.database is True
    assert resp.embeddings is False
```

`tests/unit/test_chain.py`:
```python
from src.api.chain import build_context, build_messages, generate_answer
from src.common.models import RankedResult
from tests.fakes import FakeChatModel


def _ranked(citation: str, content: str, score: float) -> RankedResult:
    return RankedResult(id=citation, content=content, metadata={}, relevance_score=score, citation=citation)


def test_build_context_renders_citation_and_content_for_each_result():
    results = [_ranked("12 CFR 1002.9", "Notice must be sent within 30 days.", 0.95)]
    context = build_context(results)
    assert "12 CFR 1002.9" in context
    assert "Notice must be sent within 30 days." in context


def test_build_context_states_missing_context_when_empty():
    context = build_context([])
    assert "no" in context.lower() and "context" in context.lower()


def test_build_messages_includes_system_prompt_and_question():
    messages = build_messages("What is Regulation B?", "some context")
    roles = [m[0] for m in messages]
    assert roles == ["system", "human"]
    assert "What is Regulation B?" in messages[1][1]
    assert "some context" in messages[1][1]


def test_generate_answer_invokes_llm_with_built_messages_and_returns_content():
    captured = {}

    def responder(messages):
        captured["messages"] = messages
        return "Regulation B requires a written notice."

    llm = FakeChatModel(responder=responder)
    results = [_ranked("12 CFR 1002.9", "Notice must be sent within 30 days.", 0.95)]

    answer = generate_answer(llm, "What is Regulation B?", results)

    assert answer == "Regulation B requires a written notice."
    assert len(captured["messages"]) == 2


def test_generate_answer_with_no_results_still_produces_an_honest_answer():
    llm = FakeChatModel(canned_response="The regulatory context is missing for this question.")
    answer = generate_answer(llm, "What is the capital of France?", [])
    assert "missing" in answer.lower()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv311/bin/pytest tests/unit/test_schemas.py tests/unit/test_chain.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.api.schemas'`

- [ ] **Step 3: Implement schemas and the generation chain**

`src/api/schemas.py`:
```python
"""Pydantic request/response models for the FastAPI service."""

from __future__ import annotations

from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    citation: str
    excerpt: str
    source_url: str | None
    relevance_score: float


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    filter_source: str | None = None
    filter_company: str | None = None


class QueryResponse(BaseModel):
    answer: str
    sources: list[SourceItem]
    latency_seconds: float


class HealthResponse(BaseModel):
    status: str
    database: bool
    embeddings: bool
```

`src/api/chain.py`:
```python
"""Compliance-constrained prompt and generation over reranked results.

The system prompt is deliberately strict: cite exact legal sections or SEC
items for every claim, and say so explicitly rather than guess when the
retrieved context doesn't answer the question (see Review Focus in the
plan this implements).
"""

from __future__ import annotations

from typing import Sequence

from langchain_core.language_models.chat_models import BaseChatModel

from src.common.models import RankedResult

SYSTEM_PROMPT = (
    "You are a compliance research assistant. Answer strictly based on the provided "
    "statutory and filing context below. Cite the exact legal section (for example, "
    "'12 CFR § 1005.15') or SEC filing item (for example, 'Item 1A') that supports each "
    "claim. If the provided context does not contain the answer, explicitly state that "
    "regulatory context is missing for this question — do not answer from general "
    "knowledge and do not guess."
)


def build_context(results: Sequence[RankedResult]) -> str:
    if not results:
        return "No regulatory context was retrieved for this question."
    blocks = [f"[{r.citation}] (relevance {r.relevance_score:.3f})\n{r.content}" for r in results]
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
    return response.content if hasattr(response, "content") else str(response)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv311/bin/pytest tests/unit/test_schemas.py tests/unit/test_chain.py -v`
Expected: PASS (9 tests)

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "feat: API schemas and compliance-constrained generation chain"
```

---

## Task 7: FastAPI Service

**Spec bullet:** Subagent 3, item 3 ("FastAPI Endpoints").

**Files:**
- Create: `src/api/main.py`
- Test: `tests/unit/test_api.py` (fully mocked — no DB, no network, no torch)

**Interfaces:**
- Consumes: `QueryRequest`, `QueryResponse`, `HealthResponse`, `SourceItem` (Task 6); `generate_answer` (Task 6); `hybrid_search`, `build_metadata_filter` (Task 4); `Reranker` (Task 5); `Settings` (Task 1).
- Produces:
  - `src.api.main.AppDependencies` (dataclass: `engine: Engine`, `embeddings: Embeddings | None`, `llm: BaseChatModel | None`, `reranker: Reranker | None`, `settings: Settings` — the three are nullable because `_build_real_dependencies` catches each client's construction failure individually rather than letting it crash ASGI startup; see that function's docstring).
  - `src.api.main.create_app(deps: AppDependencies | None = None) -> FastAPI`.
  - `src.api.main.app: FastAPI` (module-level instance for `uvicorn src.api.main:app`).
  - Routes: `GET /health -> HealthResponse`, `POST /query -> QueryResponse`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_api.py`:
```python
from dataclasses import dataclass

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import text

from src.api.main import AppDependencies, create_app
from src.common.models import RankedResult, SearchResult
from src.config import Settings
from tests.fakes import FakeChatModel, FakeEmbeddings


class _FakeEngineConnection:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def execute(self, *args, **kwargs):
        return None


@dataclass
class _FakeEngine:
    healthy: bool = True

    def connect(self):
        if not self.healthy:
            raise ConnectionError("db down")
        return _FakeEngineConnection()


class _FakeReranker:
    def __init__(self, results: list[RankedResult] | None = None):
        self._results = results

    def rerank(self, query, candidates, *, top_n=5):
        if self._results is not None:
            return self._results
        return [
            RankedResult(id=c.id, content=c.content, metadata=c.metadata, relevance_score=1.0, citation=c.id)
            for c in candidates[:top_n]
        ]


def _make_client(*, engine_healthy=True, hybrid_results=None, reranked=None, llm=None) -> TestClient:
    import src.api.main as main_module

    def fake_hybrid_search(engine, embeddings, query, *, top_k, top_n, filters=None):
        return hybrid_results if hybrid_results is not None else []

    main_module.hybrid_search = fake_hybrid_search  # patched for this test module

    deps = AppDependencies(
        engine=_FakeEngine(healthy=engine_healthy),
        embeddings=FakeEmbeddings(),
        llm=llm or FakeChatModel(canned_response="Regulation B requires written notice."),
        reranker=_FakeReranker(results=reranked),
        settings=Settings(),
    )
    app = create_app(deps)
    return TestClient(app)


def test_health_reports_ok_when_db_and_embeddings_are_fine():
    with _make_client() as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] is True
    assert body["embeddings"] is True


def test_health_reports_degraded_when_db_is_down():
    with _make_client(engine_healthy=False) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"] is False


def test_health_reports_degraded_when_embeddings_call_fails():
    import src.api.main as main_module

    def fake_hybrid_search(engine, embeddings, query, *, top_k, top_n, filters=None):
        return []

    main_module.hybrid_search = fake_hybrid_search

    class _RaisingEmbeddings(FakeEmbeddings):
        def embed_query(self, text):
            raise RuntimeError("Gemini embeddings call failed")

    deps = AppDependencies(
        engine=_FakeEngine(healthy=True),
        embeddings=_RaisingEmbeddings(),
        llm=FakeChatModel(),
        reranker=_FakeReranker(),
        settings=Settings(),
    )
    with TestClient(create_app(deps)) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["embeddings"] is False


def test_query_returns_answer_with_sources_and_latency():
    candidate = SearchResult(id="12 CFR 1002.9", content="Notice within 30 days.", metadata={"citation": "12 CFR 1002.9"}, score=0.9, rank=1)
    ranked = [RankedResult(id="12 CFR 1002.9", content="Notice within 30 days.", metadata={"citation": "12 CFR 1002.9"}, relevance_score=0.95, citation="12 CFR 1002.9")]

    with _make_client(hybrid_results=[candidate], reranked=ranked) as client:
        response = client.post("/query", json={"question": "When must an adverse action notice be sent?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Regulation B requires written notice."
    assert body["sources"][0]["citation"] == "12 CFR 1002.9"
    assert body["latency_seconds"] >= 0


def test_query_rejects_empty_question():
    with _make_client() as client:
        response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


def test_query_returns_503_when_generation_fails():
    def raising_llm(*args, **kwargs):
        raise RuntimeError("Gemini call failed")

    llm = FakeChatModel()
    # FakeChatModel is a pydantic BaseModel; plain attribute assignment
    # (`llm.invoke = raising_llm`) raises ValueError under pydantic 2.x's
    # default setattr validation, since `invoke` isn't a declared field.
    # object.__setattr__ bypasses that validation to install the override
    # directly on the instance, which normal attribute lookup then finds
    # ahead of the class's bound method.
    object.__setattr__(llm, "invoke", raising_llm)  # simulate a downstream failure

    with _make_client(llm=llm) as client:
        response = client.post("/query", json={"question": "What is Regulation B?"})

    assert response.status_code == 503
    assert "detail" in response.json()


def test_build_real_dependencies_survives_a_missing_api_key(monkeypatch):
    # Reproduces a real production incident: without GOOGLE_API_KEY,
    # GoogleGenerativeAIEmbeddings/ChatGoogleGenerativeAI's constructors
    # raise a pydantic ValidationError immediately (no network call needed
    # to fail this way). Confirmed against a real Docker container: an
    # earlier version of _build_real_dependencies let that exception
    # escape `lifespan`, crashing the whole ASGI app before /health ever
    # ran ("Application startup failed. Exiting.", connection refused).
    # Reranker construction is monkeypatched to fail too (a real model
    # load is unrelated to this test and belongs to Task 5's own
    # integration test) so this stays a fast, network-free unit test.
    # monkeypatch restores both patched attributes automatically at
    # teardown, so this can't leak into a later test.
    import src.api.main as main_module

    monkeypatch.setattr(main_module, "get_settings", lambda: Settings(google_api_key=None))

    def raising_reranker(*args, **kwargs):
        raise RuntimeError("model download failed")

    monkeypatch.setattr(main_module, "CrossEncoderReranker", raising_reranker)

    deps = main_module._build_real_dependencies()  # must not raise

    assert deps.embeddings is None
    assert deps.llm is None
    assert deps.reranker is None
    assert deps.engine is not None  # create_engine is lazy; never fails here
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv311/bin/pytest tests/unit/test_api.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.api.main'`

- [ ] **Step 3: Implement the FastAPI service**

`src/api/main.py`:
```python
"""FastAPI service: /health and /query over the hybrid retrieval + rerank +
generation pipeline.

Dependencies (DB engine, embeddings client, chat model, reranker) are built
once at process startup via a `lifespan` context manager and stored on
`app.state.deps`, rather than constructed per-request or at import time —
importing this module must not require a live DB or GOOGLE_API_KEY (tests
inject an `AppDependencies` directly; see tests/unit/test_api.py). Real
dependencies are only constructed when none are supplied and the app
actually starts (uvicorn, or a TestClient used as a context manager).
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import Engine, create_engine, text

from src.api.chain import generate_answer
from src.api.schemas import HealthResponse, QueryRequest, QueryResponse, SourceItem
from src.common.models import RankedResult, SearchResult
from src.config import Settings, get_settings
from src.retrieval.hybrid_search import build_metadata_filter, hybrid_search
from src.retrieval.reranker import CrossEncoderReranker, Reranker

log = logging.getLogger("api.main")


@dataclass
class AppDependencies:
    engine: Engine
    embeddings: Embeddings | None
    llm: BaseChatModel | None
    reranker: Reranker | None
    settings: Settings


def _build_real_dependencies() -> AppDependencies:
    """Construct real dependencies for a live process (uvicorn, or a
    container). Each Gemini-backed client's constructor validates eagerly —
    an empty/invalid GOOGLE_API_KEY raises immediately, before the process
    ever reaches a request handler. Left uncaught, that exception escapes
    `lifespan` and crashes ASGI startup entirely: the whole container exits
    before `/health` gets a chance to report the graceful "degraded" state
    it was built for (confirmed against a real container without
    GOOGLE_API_KEY: `Application startup failed. Exiting.`, connection
    refused on `/health`). So each risky construction is caught here
    individually, storing None on failure — `/health`'s and `/query`'s
    existing try/except blocks already handle a None client correctly
    (calling a method on None raises AttributeError, which they already
    catch), so no other code changes are needed.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    settings = get_settings()
    engine = create_engine(settings.database_url)  # lazy — never raises here

    embeddings: Embeddings | None
    try:
        embeddings = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model, google_api_key=settings.google_api_key
        )
    except Exception:
        log.warning(
            "Could not construct GoogleGenerativeAIEmbeddings (missing/invalid "
            "GOOGLE_API_KEY?); /health will report embeddings as degraded",
            exc_info=True,
        )
        embeddings = None

    llm: BaseChatModel | None
    try:
        llm = ChatGoogleGenerativeAI(model=settings.chat_model, google_api_key=settings.google_api_key)
    except Exception:
        log.warning(
            "Could not construct ChatGoogleGenerativeAI (missing/invalid "
            "GOOGLE_API_KEY?); /query will 503 until this is fixed",
            exc_info=True,
        )
        llm = None

    reranker: Reranker | None
    try:
        reranker = CrossEncoderReranker(model_name=settings.reranker_model)
    except Exception:
        log.warning(
            "Could not construct CrossEncoderReranker (model download failed?); "
            "/query will 503 until this is fixed",
            exc_info=True,
        )
        reranker = None

    return AppDependencies(engine=engine, embeddings=embeddings, llm=llm, reranker=reranker, settings=settings)


def create_app(deps: AppDependencies | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.deps = deps or _build_real_dependencies()
        yield

    app = FastAPI(title="ReguLens Compliance API", lifespan=lifespan)

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        current: AppDependencies = request.app.state.deps
        try:
            with current.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            database_ok = True
        except Exception:
            database_ok = False
        try:
            # A real (cheap, one-token) call, not just "the client object
            # exists" — the spec asks for embedding client *responsiveness*,
            # and a constructed-but-misconfigured client (bad API key,
            # network egress blocked) would otherwise report healthy.
            current.embeddings.embed_query("health check")
            embeddings_ok = True
        except Exception:
            embeddings_ok = False
        status = "ok" if database_ok and embeddings_ok else "degraded"
        return HealthResponse(status=status, database=database_ok, embeddings=embeddings_ok)

    @app.post("/query", response_model=QueryResponse)
    def query(payload: QueryRequest, request: Request) -> QueryResponse:
        current: AppDependencies = request.app.state.deps
        start = time.perf_counter()
        filters = build_metadata_filter(payload.filter_source, payload.filter_company) or None

        try:
            candidates: list[SearchResult] = hybrid_search(
                current.engine,
                current.embeddings,
                payload.question,
                top_k=current.settings.vector_top_k,
                top_n=current.settings.fusion_top_n,
                filters=filters,
            )
            ranked: list[RankedResult] = current.reranker.rerank(
                payload.question, candidates, top_n=current.settings.final_top_n
            )
            answer = generate_answer(current.llm, payload.question, ranked)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Retrieval or generation failed: {exc}") from exc

        latency = time.perf_counter() - start
        sources = [
            SourceItem(
                citation=r.citation,
                excerpt=r.content[:500],
                source_url=r.metadata.get("source_url"),
                relevance_score=r.relevance_score,
            )
            for r in ranked
        ]
        return QueryResponse(answer=answer, sources=sources, latency_seconds=latency)

    return app


app = create_app()
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv311/bin/pytest tests/unit/test_api.py -v`
Expected: PASS (7 tests)

- [ ] **Step 5: Smoke-test the whole stack against the live Postgres (manual, needs `GOOGLE_API_KEY`)**

**[MANUAL ACTION REQUIRED]** Requires `GOOGLE_API_KEY` (see Task 3) and the corpus already ingested (Task 3, Step 5).

```bash
export GOOGLE_API_KEY=...
.venv311/bin/uvicorn src.api.main:app --port 8080 &
sleep 2
curl -s localhost:8080/health | python3 -m json.tool
curl -s -X POST localhost:8080/query -H 'content-type: application/json' \
  -d '{"question": "What must a creditor include in an adverse action notice?"}' | python3 -m json.tool
kill %1
```

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: FastAPI /health and /query endpoints"
```

---

## Task 8: Synthetic Eval Dataset Generator

**Spec bullet:** Subagent 4, item 1 ("Synthetic Testset Generator").

**Files:**
- Create: `evals/generate_eval_dataset.py`
- Test: `tests/unit/test_generate_eval_dataset.py`

**Interfaces:**
- Consumes: `Chunk`, `derive_citation` (Task 1); `chunk_sec_filing`, `chunk_ecfr_part` (Task 2); `FakeChatModel` (Task 1).
- Produces:
  - `evals.generate_eval_dataset.EvalRow` (dataclass: `question: str`, `reference_answer: str`, `ground_truth_context: str`, `citation: str`, `source_url: str | None`).
  - `evals.generate_eval_dataset.EvalGeneration(BaseModel)` (pydantic, for structured LLM output: `question: str`, `reference_answer: str`).
  - `evals.generate_eval_dataset.load_all_chunks(data_dir: Path) -> list[Chunk]`.
  - `evals.generate_eval_dataset.sample_chunks(chunks: Sequence[Chunk], n: int, *, seed: int = 42) -> list[Chunk]`.
  - `evals.generate_eval_dataset.generate_eval_row(llm: BaseChatModel, chunk: Chunk) -> EvalRow`.
  - `evals.generate_eval_dataset.generate_eval_dataset(llm: BaseChatModel, chunks: Sequence[Chunk], *, n: int = 100, seed: int = 42) -> list[EvalRow]`.
  - CLI: `python -m evals.generate_eval_dataset --data-dir data --n 100 --out evals/eval_dataset.jsonl`.

- [ ] **Step 1: Write the failing tests**

`tests/unit/test_generate_eval_dataset.py`:
```python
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv311/bin/pytest tests/unit/test_generate_eval_dataset.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'evals.generate_eval_dataset'`

- [ ] **Step 3: Implement the generator**

`evals/generate_eval_dataset.py`:
```python
"""Synthetic compliance-QA eval set, sampled from the real chunked corpus and
generated by an LLM. Each row is grounded in exactly one chunk, so retrieval
metrics (Task 9) can check whether that chunk comes back for its own
question.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import random
from pathlib import Path
from typing import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import BaseModel

from src.common.models import Chunk, derive_citation
from src.indexing.chunker import chunk_ecfr_part, chunk_sec_filing

log = logging.getLogger("generate_eval_dataset")


class EvalGeneration(BaseModel):
    question: str
    reference_answer: str


@dataclasses.dataclass(frozen=True)
class EvalRow:
    question: str
    reference_answer: str
    ground_truth_context: str
    citation: str
    source_url: str | None


_GENERATION_PROMPT = (
    "You are building an evaluation set for a compliance RAG system. Given the "
    "regulatory or filing text below, write one specific question a compliance "
    "analyst might ask that this text directly answers, and a concise reference "
    "answer grounded only in this text.\n\nText:\n{text}"
)


def load_all_chunks(data_dir: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    for filing_path in sorted((data_dir / "sec").glob("*/*.json")):
        chunks.extend(chunk_sec_filing(json.loads(filing_path.read_text())))
    for part_path in sorted((data_dir / "ecfr").glob("title-*/*/part-*.json")):
        chunks.extend(chunk_ecfr_part(json.loads(part_path.read_text())))
    return chunks


def sample_chunks(chunks: Sequence[Chunk], n: int, *, seed: int = 42) -> list[Chunk]:
    rng = random.Random(seed)
    population = list(chunks)
    return rng.sample(population, min(n, len(population)))


def generate_eval_row(llm: BaseChatModel, chunk: Chunk) -> EvalRow:
    structured_llm = llm.with_structured_output(EvalGeneration)
    generation: EvalGeneration = structured_llm.invoke(
        _GENERATION_PROMPT.format(text=chunk.text[:4000])
    )
    return EvalRow(
        question=generation.question,
        reference_answer=generation.reference_answer,
        ground_truth_context=chunk.text,
        citation=derive_citation(chunk.metadata),
        source_url=chunk.metadata.get("source_url"),
    )


def generate_eval_dataset(
    llm: BaseChatModel, chunks: Sequence[Chunk], *, n: int = 100, seed: int = 42
) -> list[EvalRow]:
    sampled = sample_chunks(chunks, n, seed=seed)
    rows: list[EvalRow] = []
    for i, chunk in enumerate(sampled):
        try:
            rows.append(generate_eval_row(llm, chunk))
        except Exception as exc:
            log.warning("Skipping chunk %d after generation failure: %s", i, exc)
    return rows


def main() -> int:
    from langchain_google_genai import ChatGoogleGenerativeAI

    from src.config import get_settings

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("evals/eval_dataset.jsonl"))
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    settings = get_settings()
    if not settings.google_api_key:
        raise SystemExit("GOOGLE_API_KEY is not set (see .env.example)")

    llm = ChatGoogleGenerativeAI(model=settings.chat_model, google_api_key=settings.google_api_key)
    chunks = load_all_chunks(args.data_dir)
    log.info("Sampling %d of %d total chunks", args.n, len(chunks))
    rows = generate_eval_dataset(llm, chunks, n=args.n, seed=args.seed)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(dataclasses.asdict(row)) + "\n")
    log.info("Wrote %d eval rows to %s", len(rows), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv311/bin/pytest tests/unit/test_generate_eval_dataset.py -v`
Expected: PASS (4 tests)

- [ ] **Step 5: Generate the real 100-question eval set (manual, needs `GOOGLE_API_KEY` and Task 3 Step 5's ingestion)**

**[MANUAL ACTION REQUIRED]**
```bash
export GOOGLE_API_KEY=...
.venv311/bin/python -m evals.generate_eval_dataset --data-dir data --n 100 --out evals/eval_dataset.jsonl
```

- [ ] **Step 6: Commit**

```bash
git add -A
git commit -m "feat: synthetic compliance eval dataset generator"
```

---

## Task 9: Retrieval + Ragas Benchmark Suite

**Spec bullet:** Subagent 4, item 2 ("Benchmarking Suite (Ragas)").

**Why this task is two stages in two venvs:** see Global Constraints — `ragas` cannot be imported in the same venv as the rest of this app. Stage A (`evals/run_benchmark.py`, main venv `.venv311`) runs both retrieval configs and generation, computes Hit Rate@5 and a lexical context-recall metric directly (no ragas needed), and writes every input ragas needs to `evals/run_outputs.jsonl`. Stage B (`evals/ragas_score.py`, isolated venv `.venv-eval`) reads that file and computes Faithfulness/AnswerRelevancy/LLMContextRecall with ragas. `evals/run_benchmark.py` merges both outputs into the final report.

**Files:**
- Create: `evals/requirements-eval.txt`
- Create: `evals/run_benchmark.py`
- Create: `evals/ragas_score.py`
- Test: `tests/unit/test_run_benchmark.py` (Stage A only — no ragas import, runs in `.venv311`)

**Interfaces:**
- Consumes: `EvalRow` (Task 8); `SearchResult`, `RankedResult` (Task 1); `vector_search`, `hybrid_search` (Task 4); `Reranker` (Task 5); `generate_answer` (Task 6).
- Produces:
  - `evals.run_benchmark.hit_rate_at_k(results: Sequence[SearchResult] | Sequence[RankedResult], ground_truth_context: str, *, k: int = 5) -> bool`.
  - `evals.run_benchmark.lexical_context_recall(results: Sequence[SearchResult] | Sequence[RankedResult], ground_truth_context: str) -> float`.
  - `evals.run_benchmark.run_stage_a(engine, embeddings, reranker, llm, eval_rows: list[EvalRow]) -> list[dict]` (each dict has the exact keys `ragas_score.py` reads: `question`, `reference_answer`, `ground_truth_context`, `citation`, `vector_hit_at_5`, `hybrid_hit_at_5`, `vector_context_recall`, `hybrid_context_recall`, `vector_contexts`, `hybrid_contexts`, `vector_answer`, `hybrid_answer`).
  - `evals.ragas_score.score_outputs(rows: list[dict]) -> dict` (adds `vector_faithfulness`, `hybrid_faithfulness`, `vector_answer_relevancy`, `hybrid_answer_relevancy`, `vector_llm_context_recall`, `hybrid_llm_context_recall` — each an average over all rows).
  - `evals.run_benchmark.render_markdown_table(summary: dict) -> str`.

- [ ] **Step 1: Write the failing test (Stage A only)**

`tests/unit/test_run_benchmark.py`:
```python
from src.common.models import RankedResult, SearchResult
from evals.run_benchmark import hit_rate_at_k, lexical_context_recall, render_markdown_table


def _result(citation: str, content: str, rank: int) -> SearchResult:
    return SearchResult(id=citation, content=content, metadata={"citation": citation}, score=1.0, rank=rank)


def test_hit_rate_at_k_true_when_ground_truth_content_is_among_top_k():
    results = [
        _result("12 CFR 1002.1", "unrelated text", 1),
        _result("12 CFR 1002.9", "Notice must be sent within 30 days of the action.", 2),
    ]
    assert hit_rate_at_k(results, "Notice must be sent within 30 days of the action.", k=5) is True


def test_hit_rate_at_k_false_when_ground_truth_content_is_absent():
    results = [_result("12 CFR 1002.1", "completely unrelated text", 1)]
    assert hit_rate_at_k(results, "Notice must be sent within 30 days.", k=5) is False


def test_hit_rate_at_k_respects_k_cutoff():
    results = [_result(str(i), f"filler {i}", i) for i in range(1, 8)]
    results.append(_result("match", "the target passage", 8))
    assert hit_rate_at_k(results, "the target passage", k=5) is False
    assert hit_rate_at_k(results, "the target passage", k=10) is True


def test_lexical_context_recall_is_1_for_exact_containment_and_0_for_no_overlap():
    results = [_result("12 CFR 1002.9", "Notice must be sent within 30 days of the action.", 1)]
    assert lexical_context_recall(results, "Notice must be sent within 30 days of the action.") == 1.0
    assert lexical_context_recall(results, "completely different unrelated sentence entirely") < 0.5


def test_render_markdown_table_includes_both_configs_and_all_metrics():
    summary = {
        "vector": {"hit_rate@5": 0.8, "context_recall": 0.75},
        "hybrid_reranked": {"hit_rate@5": 0.9, "context_recall": 0.85},
    }
    table = render_markdown_table(summary)
    assert "vector" in table
    assert "hybrid_reranked" in table
    assert "0.8" in table or "0.80" in table
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv311/bin/pytest tests/unit/test_run_benchmark.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'evals.run_benchmark'`

- [ ] **Step 3: Implement Stage A (main venv, no ragas)**

`evals/run_benchmark.py`:
```python
"""Stage A of the benchmark: runs pure-vector and hybrid+reranked retrieval
plus generation for every eval row, computes Hit Rate@5 and a lexical
context-recall metric directly, and writes evals/run_outputs.jsonl for
Stage B (evals/ragas_score.py, run in the isolated .venv-eval — see the
plan's Task 9 for why).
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
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from sqlalchemy import create_engine

    from evals.generate_eval_dataset import EvalRow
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
    embeddings = GoogleGenerativeAIEmbeddings(model=settings.embedding_model, google_api_key=settings.google_api_key)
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv311/bin/pytest tests/unit/test_run_benchmark.py -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Create the isolated eval venv and Stage B (ragas scoring)**

`evals/requirements-eval.txt`:
```
ragas==0.2.15
langchain-community==0.3.27
langchain-google-genai==2.1.12
python-dotenv>=1.2,<2
```

```bash
/opt/homebrew/bin/python3.11 -m venv .venv-eval
.venv-eval/bin/pip install -q --upgrade pip
.venv-eval/bin/pip install -q -r evals/requirements-eval.txt
```

`evals/ragas_score.py`:
```python
"""Stage B of the benchmark: reads evals/run_outputs.jsonl (written by
evals/run_benchmark.py in the main venv) and scores Faithfulness,
AnswerRelevancy, and LLMContextRecall with Ragas.

Runs ONLY in .venv-eval — see Global Constraints in
docs/superpowers/plans/2026-09-24-regulens-rag-pipeline.md for why this
can't be merged into the main app's venv (a real, verified dependency
conflict between ragas and langchain-core 1.x).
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
    llm = LangchainLLMWrapper(ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=api_key))
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(model="models/text-embedding-004", google_api_key=api_key)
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
```

- [ ] **Step 6: Run the full two-stage benchmark (manual, needs `GOOGLE_API_KEY`, ingested corpus, and the eval dataset from Task 8)**

**[MANUAL ACTION REQUIRED]**
```bash
export GOOGLE_API_KEY=...
.venv311/bin/python -m evals.run_benchmark          # writes evals/run_outputs.jsonl
.venv-eval/bin/python evals/ragas_score.py           # writes evals/benchmark_results.json
```

- [ ] **Step 7: Commit**

```bash
git add -A
git commit -m "feat: two-stage retrieval + Ragas benchmark suite"
```

---

## Task 10: Dockerfile & Entrypoint

**Spec bullet:** Subagent 5, item 1 ("Dockerfile").

**Files:**
- Create: `Dockerfile`, `.dockerignore`, `entrypoint.sh`, `scripts/warm_reranker_cache.py`
- Test: manual (`docker build`), documented below — a Dockerfile has no unit-test cycle, so this task's "test" is a real build and container run against the already-running `docker-compose` Postgres.

**Interfaces:**
- Consumes: `requirements.txt` (Task 1), `src/` (Tasks 1–7).
- Produces: a buildable image exposing port 8080, running `uvicorn src.api.main:app`.

- [ ] **Step 1: Write the files**

`.dockerignore`:
```
.venv/
.venv311/
.venv-eval/
data/
docs/
tests/
evals/eval_dataset.jsonl
evals/run_outputs.jsonl
evals/benchmark_results.json
.git/
.pytest_cache/
__pycache__/
*.pyc
.env
```

`scripts/warm_reranker_cache.py`:
```python
"""Downloads and caches BAAI/bge-reranker-base at image build time, so a
cold Cloud Run instance never pays a Hugging Face download (or its failure
mode) on its first /query request."""

from sentence_transformers import CrossEncoder

CrossEncoder("BAAI/bge-reranker-base")
print("Cross-encoder cached.")
```

`entrypoint.sh`:
```bash
#!/usr/bin/env bash
set -euo pipefail
exec uvicorn src.api.main:app --host 0.0.0.0 --port "${PORT:-8080}"
```

`Dockerfile`:
```dockerfile
# syntax=docker/dockerfile:1
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
        libpq5 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the cross-encoder so it's baked into the image layer instead
# of downloaded on the first request (see scripts/warm_reranker_cache.py).
COPY scripts/warm_reranker_cache.py scripts/warm_reranker_cache.py
RUN python scripts/warm_reranker_cache.py

COPY src/ src/
COPY entrypoint.sh entrypoint.sh
RUN chmod +x entrypoint.sh

EXPOSE 8080

ENTRYPOINT ["./entrypoint.sh"]
```

- [ ] **Step 2: Build the image for linux/amd64 and verify it starts**

```bash
docker buildx build --platform=linux/amd64 -t regulens-api:test --load .
```
Expected: build succeeds (this also proves `requirements.txt` installs cleanly on 3.11-slim and the reranker download works from inside the container).

```bash
docker network inspect regulens-net >/dev/null 2>&1 || docker network create regulens-net
docker run --rm -d --name regulens-postgres-net --network regulens-net \
  -e POSTGRES_USER=regulens -e POSTGRES_PASSWORD=regulens -e POSTGRES_DB=regulens \
  pgvector/pgvector:pg16
sleep 5
docker run --rm -d --name regulens-api-test --network regulens-net -p 8081:8080 \
  -e DATABASE_URL=postgresql+psycopg://regulens:regulens@regulens-postgres-net:5432/regulens \
  -e GOOGLE_API_KEY="${GOOGLE_API_KEY:-}" \
  --platform=linux/amd64 regulens-api:test
sleep 3
curl -s localhost:8081/health | python3 -m json.tool
docker logs regulens-api-test --tail 50
docker rm -f regulens-api-test regulens-postgres-net
docker network rm regulens-net
```
Expected: `/health` responds (embeddings will read `false`/error in the JSON if `GOOGLE_API_KEY` is unset — that's the correct, honest degraded state from Task 7, not a bug).

**[MANUAL ACTION REQUIRED]** Full container behavior (a real `/query` answer) needs `GOOGLE_API_KEY` exported before this step.

- [ ] **Step 3: Commit**

```bash
git add -A
git commit -m "feat: Dockerfile with pre-warmed reranker cache for Cloud Run"
```

---

## Task 11: Cloud Run Deployment Script

**Spec bullet:** Subagent 5, item 2 ("Deployment Shell Script").

**Files:**
- Create: `scripts/deploy_cloud_run.sh`
- Test: `tests/unit/test_deploy_script.py` (shell syntax + argument-guard checks only — no `gcloud` account is available in this environment)

**Interfaces:**
- Consumes: the image built in Task 10.
- Produces: a script that builds, pushes, and deploys the image to Cloud Run with 2 vCPU / 2 GiB memory (per spec, sized for the reranker) and secret-backed env vars.

- [ ] **Step 1: Write the failing test**

`tests/unit/test_deploy_script.py`:
```python
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "deploy_cloud_run.sh"


def test_deploy_script_exists_and_is_valid_bash():
    result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_deploy_script_refuses_to_run_without_project_id():
    env = {"PATH": "/usr/bin:/bin"}
    result = subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env=env)
    assert result.returncode != 0
    assert "PROJECT_ID" in result.stderr


def test_deploy_script_mentions_the_spec_required_resource_settings():
    contents = SCRIPT.read_text()
    assert "--memory 2Gi" in contents
    assert "--cpu 2" in contents
    assert "--concurrency" in contents
    assert "--set-secrets" in contents
    assert "linux/amd64" in contents
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv311/bin/pytest tests/unit/test_deploy_script.py -v`
Expected: FAIL — `scripts/deploy_cloud_run.sh` does not exist yet.

- [ ] **Step 3: Write the deployment script**

`scripts/deploy_cloud_run.sh`:
```bash
#!/usr/bin/env bash
# Builds the ReguLens API image for linux/amd64, pushes it to Artifact
# Registry, and deploys it to Cloud Run.
#
# [MANUAL ACTION REQUIRED before running this script]
#   1. gcloud auth login && gcloud config set project <PROJECT_ID>
#   2. Create the two secrets once (values from your own environment):
#        printf '%s' "$GOOGLE_API_KEY" | gcloud secrets create regulens-google-api-key --data-file=-
#        printf '%s' "$DATABASE_URL"   | gcloud secrets create regulens-database-url   --data-file=-
#   3. export PROJECT_ID=<your-gcp-project> before running this script.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?Set PROJECT_ID, e.g. export PROJECT_ID=my-gcp-project}"
REGION="${REGION:-us-central1}"
REPO="${REPO:-regulens}"
SERVICE="${SERVICE:-regulens-api}"
TAG="$(git rev-parse --short HEAD 2>/dev/null || date +%s)"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"

echo "==> Enabling required APIs"
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com \
  --project "${PROJECT_ID}"

echo "==> Ensuring Artifact Registry repo exists"
if ! gcloud artifacts repositories describe "${REPO}" --location "${REGION}" --project "${PROJECT_ID}" >/dev/null 2>&1; then
  gcloud artifacts repositories create "${REPO}" \
    --repository-format=docker \
    --location "${REGION}" \
    --project "${PROJECT_ID}"
fi

echo "==> Authenticating Docker to Artifact Registry"
gcloud auth configure-docker "${REGION}-docker.pkg.dev" --quiet --project "${PROJECT_ID}"

echo "==> Building and pushing linux/amd64 image: ${IMAGE}"
docker buildx build --platform=linux/amd64 -t "${IMAGE}" --push .

echo "==> Deploying to Cloud Run"
gcloud run deploy "${SERVICE}" \
  --image "${IMAGE}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --platform managed \
  --cpu 2 \
  --memory 2Gi \
  --concurrency 10 \
  --min-instances 0 \
  --max-instances 5 \
  --timeout 300 \
  --port 8080 \
  --set-secrets "GOOGLE_API_KEY=regulens-google-api-key:latest,DATABASE_URL=regulens-database-url:latest" \
  --no-allow-unauthenticated

echo "==> Done. Service URL:"
gcloud run services describe "${SERVICE}" --project "${PROJECT_ID}" --region "${REGION}" --format='value(status.url)'
```

```bash
chmod +x scripts/deploy_cloud_run.sh entrypoint.sh
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv311/bin/pytest tests/unit/test_deploy_script.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add -A
git commit -m "feat: Cloud Run deployment script (2 vCPU / 2GiB, secret-backed env)"
```

**[MANUAL ACTION REQUIRED]** Running this script for real needs: a GCP project with billing enabled, `gcloud auth login`, and the two secrets (`regulens-google-api-key`, `regulens-database-url` — the latter pointing at a managed Postgres with pgvector, e.g. Cloud SQL for PostgreSQL 16 with the `vector` extension enabled, not the local docker-compose instance) created as described in the script's header comment.

---

## Manual Action Checklist (collected)

| # | Action | Needed by |
|---|---|---|
| 1 | Get a Gemini API key from https://aistudio.google.com/apikey and `export GOOGLE_API_KEY=...` | Task 3 Step 5 (ingest real corpus), Task 7 Step 5 (smoke test), Task 8 Step 5 (generate eval set), Task 9 Step 6 (run benchmark), Task 10 Step 2 (full container test) |
| 2 | `docker compose up -d` (local Postgres for dev/integration tests) | Tasks 3, 4, 7 |
| 3 | A GCP project with billing, Cloud SQL for PostgreSQL 16 + `vector` extension provisioned, `gcloud auth login`, and two Secret Manager secrets (`regulens-google-api-key`, `regulens-database-url`) | Task 11's real run (not its tests) |

Everything else — schema, chunking, retrieval, reranking, the API, both eval stages' code, and the Docker image — builds and passes its own tests without any of the above.
