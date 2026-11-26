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

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import Engine, create_engine, text

from src.api.admin import require_admin, router as admin_router
from src.ask.llm import FallbackChat, build_chat_model
from src.ask.scrub import scrub
from src.ask.service import AskUnavailable, answer_question
from src.api.gstcheck import router as gstcheck_router
from src.api.payroll import router as payroll_router
from src.api.receivables import router as receivables_router
from src.api.telegram_route import router as telegram_router
from src.api.web import router as web_router
from src.api.schemas import HealthResponse, QueryRequest, QueryResponse, SourceItem
from src.bot.channel import MessageChannel, TelegramChannel
from src.common.embeddings import build_embeddings
from src.compliance.clock import today_ist
from src.compliance.obligations import Obligation, load_obligations
from src.config import Settings, get_settings
from src.retrieval.reranker import Reranker, build_reranker

log = logging.getLogger("api.main")
MAX_BODY_BYTES = 2_500_000  # two 1 MB CSV uploads plus JSON overhead


@dataclass
class AppDependencies:
    engine: Engine
    embeddings: Embeddings | None
    llm: BaseChatModel | FallbackChat | None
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

    llm: FallbackChat | None
    try:
        llm = build_chat_model(settings)
    except Exception:
        log.warning(
            "Could not construct ChatGoogleGenerativeAI (missing/invalid "
            "GOOGLE_API_KEY?); /query will 503 until this is fixed",
            exc_info=True,
        )
        llm = None

    reranker: Reranker | None
    try:
        reranker = build_reranker(settings)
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

    @app.middleware("http")
    async def limit_body_size(request: Request, call_next):
        # Uploads are capped at 1 MB per file; refuse anything far larger before reading it.
        length = request.headers.get("content-length")
        if length is not None and (not length.isdigit() or int(length) > MAX_BODY_BYTES):
            return JSONResponse(status_code=413, content={"detail": "Request is too large"})
        return await call_next(request)

    app.include_router(admin_router)
    app.include_router(receivables_router)
    app.include_router(gstcheck_router)
    app.include_router(payroll_router)
    app.include_router(telegram_router)
    app.include_router(web_router)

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

    # Admin/dev endpoint: unauthenticated access would let anyone drain the
    # shared Gemini quota. Owners use the Telegram bot instead.
    @app.post("/query", response_model=QueryResponse, dependencies=[Depends(require_admin)])
    def query(payload: QueryRequest, request: Request) -> QueryResponse:
        current: AppDependencies = request.app.state.deps
        start = time.perf_counter()
        as_of = payload.as_of or today_ist()

        try:
            result = answer_question(
                current.engine,
                current.embeddings,
                current.reranker,
                current.llm,
                current.settings,
                scrub(payload.question).text,
                as_of=as_of,
                filter_doc_type=payload.filter_doc_type,
            )
        except AskUnavailable as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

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
            for r in result.sources
        ]
        return QueryResponse(answer=result.answer, sources=sources, latency_seconds=latency)

    return app


app = create_app()
