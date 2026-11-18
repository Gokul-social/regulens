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
from dataclasses import dataclass, field
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import Engine, create_engine, text

from src.api.admin import router as admin_router
from src.api.chain import generate_answer
from src.api.telegram_route import router as telegram_router
from src.api.schemas import HealthResponse, QueryRequest, QueryResponse, SourceItem
from src.bot.channel import MessageChannel, TelegramChannel
from src.common.embeddings import build_embeddings
from src.common.models import RankedResult, SearchResult
from src.compliance.clock import today_ist
from src.compliance.obligations import Obligation, load_obligations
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
    obligations: list[Obligation] = field(default_factory=list)
    channel: MessageChannel | None = None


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
    from langchain_google_genai import ChatGoogleGenerativeAI

    settings = get_settings()
    engine = create_engine(settings.database_url)  # lazy — never raises here

    embeddings: Embeddings | None
    try:
        embeddings = build_embeddings(settings)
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

    return AppDependencies(
        engine=engine,
        embeddings=embeddings,
        llm=llm,
        reranker=reranker,
        settings=settings,
        obligations=load_obligations(),
        channel=TelegramChannel(settings.telegram_bot_token) if settings.telegram_bot_token else None,
    )


def create_app(deps: AppDependencies | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.deps = deps or _build_real_dependencies()
        yield

    app = FastAPI(title="ReguLens Compliance API", lifespan=lifespan)

    app.include_router(admin_router)
    app.include_router(telegram_router)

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
        filters = build_metadata_filter(payload.filter_doc_type) or None
        as_of = payload.as_of or today_ist()

        try:
            candidates: list[SearchResult] = hybrid_search(
                current.engine,
                current.embeddings,
                payload.question,
                top_k=current.settings.vector_top_k,
                top_n=current.settings.fusion_top_n,
                filters=filters,
                as_of=as_of,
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
                effective_from=r.metadata.get("effective_from"),
                status=r.metadata.get("status"),
                confidence=r.metadata.get("confidence"),
            )
            for r in ranked
        ]
        return QueryResponse(answer=answer, sources=sources, latency_seconds=latency)

    return app


app = create_app()
