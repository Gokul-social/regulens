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


@dataclass
class AppDependencies:
    engine: Engine
    embeddings: Embeddings
    llm: BaseChatModel
    reranker: Reranker
    settings: Settings


def _build_real_dependencies() -> AppDependencies:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    settings = get_settings()
    return AppDependencies(
        engine=create_engine(settings.database_url),
        embeddings=GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model, google_api_key=settings.google_api_key
        ),
        llm=ChatGoogleGenerativeAI(model=settings.chat_model, google_api_key=settings.google_api_key),
        reranker=CrossEncoderReranker(model_name=settings.reranker_model),
        settings=settings,
    )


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
