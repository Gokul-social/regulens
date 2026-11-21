from dataclasses import dataclass
from datetime import date

from fastapi.testclient import TestClient

from src.api.main import AppDependencies, create_app
from src.common.models import RankedResult, SearchResult
from src.config import Settings
from tests.fakes import FakeChatModel, FakeEmbeddings


ADMIN_TOKEN = "test-admin-token"
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN_TOKEN}"}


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


def _make_client(monkeypatch, *, engine_healthy=True, hybrid_results=None, reranked=None, llm=None) -> TestClient:
    import src.ask.service as ask_service

    def fake_hybrid_search(engine, embeddings, query, *, top_k, top_n, filters=None, as_of=None):
        return hybrid_results if hybrid_results is not None else []

    monkeypatch.setattr(ask_service, "hybrid_search", fake_hybrid_search)

    deps = AppDependencies(
        engine=_FakeEngine(healthy=engine_healthy),
        embeddings=FakeEmbeddings(),
        llm=llm or FakeChatModel(canned_response="Regulation B requires written notice."),
        reranker=_FakeReranker(results=reranked),
        settings=Settings(admin_token=ADMIN_TOKEN),
    )
    app = create_app(deps)
    return TestClient(app, headers=ADMIN_HEADERS)


def test_health_reports_ok_when_db_and_embeddings_are_fine(monkeypatch):
    with _make_client(monkeypatch) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["database"] is True
    assert body["embeddings"] is True


def test_health_reports_degraded_when_db_is_down(monkeypatch):
    with _make_client(monkeypatch, engine_healthy=False) as client:
        response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "degraded"
    assert body["database"] is False


def test_health_reports_degraded_when_embeddings_call_fails(monkeypatch):
    import src.ask.service as ask_service

    def fake_hybrid_search(engine, embeddings, query, *, top_k, top_n, filters=None, as_of=None):
        return []

    monkeypatch.setattr(ask_service, "hybrid_search", fake_hybrid_search)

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


def test_query_returns_answer_with_sources_and_latency(monkeypatch):
    candidate = SearchResult(id="12 CFR 1002.9", content="Notice within 30 days.", metadata={"citation": "12 CFR 1002.9"}, score=0.9, rank=1)
    ranked = [RankedResult(id="12 CFR 1002.9", content="Notice within 30 days.", metadata={"citation": "12 CFR 1002.9"}, relevance_score=0.95, citation="12 CFR 1002.9")]

    with _make_client(monkeypatch, hybrid_results=[candidate], reranked=ranked) as client:
        response = client.post("/query", json={"question": "When must an adverse action notice be sent?"})

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Regulation B requires written notice.\n\nConfirm with your CA."
    assert body["sources"][0]["citation"] == "12 CFR 1002.9"
    assert body["latency_seconds"] >= 0


def test_query_ignores_removed_filter_company_field(monkeypatch):
    with _make_client(monkeypatch) as client:
        response = client.post("/query", json={"question": "What is GST?", "filter_company": "acme"})
    assert response.status_code == 200


def test_query_rejects_empty_question(monkeypatch):
    with _make_client(monkeypatch) as client:
        response = client.post("/query", json={"question": ""})
    assert response.status_code == 422


def test_query_returns_503_when_generation_fails(monkeypatch):
    def raising_llm(*args, **kwargs):
        raise RuntimeError("Gemini call failed")

    llm = FakeChatModel()
    # FakeChatModel is a pydantic model with extra="ignore" (inherited from
    # BaseChatModel), so plain `llm.invoke = raising_llm` raises
    # `ValueError: "FakeChatModel" object has no field "invoke"` under
    # pydantic 2.13 / langchain-core 1.6 (the versions pinned in
    # requirements.txt). object.__setattr__ bypasses pydantic's __setattr__
    # to install the instance override directly, which is what this test
    # needs to simulate a downstream failure.
    object.__setattr__(llm, "invoke", raising_llm)

    with _make_client(monkeypatch, llm=llm) as client:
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


def test_query_defaults_as_of_to_today_ist(monkeypatch):
    import src.api.main as main_module
    import src.ask.service as ask_service

    captured = {}

    def capturing_search(engine, embeddings, query, *, top_k, top_n, filters=None, as_of=None):
        captured["as_of"] = as_of
        captured["filters"] = filters
        return []

    monkeypatch.setattr(main_module, "today_ist", lambda: date(2026, 3, 5))
    with _make_client(monkeypatch) as client:
        monkeypatch.setattr(ask_service, "hybrid_search", capturing_search)
        client.post("/query", json={"question": "What is GST?"})
        assert captured["as_of"] == date(2026, 3, 5)
        client.post("/query", json={"question": "What is GST?", "as_of": "2024-01-01", "filter_doc_type": "act"})
        assert captured["as_of"] == date(2024, 1, 1)
        assert captured["filters"] == {"doc_type": "act"}


def test_query_sources_expose_effective_from_status_confidence(monkeypatch):
    meta = {"citation": "Rule A", "effective_from": "2017-07-01", "status": "draft", "confidence": "secondary_only"}
    ranked = [RankedResult(id="a", content="Body.", metadata=meta, relevance_score=0.9, citation="Rule A")]
    with _make_client(monkeypatch, hybrid_results=[], reranked=ranked) as client:
        body = client.post("/query", json={"question": "Q?"}).json()
    src = body["sources"][0]
    assert (src["effective_from"], src["status"], src["confidence"]) == ("2017-07-01", "draft", "secondary_only")


def test_query_ignores_old_filter_source_field(monkeypatch):
    with _make_client(monkeypatch) as client:
        response = client.post("/query", json={"question": "What is GST?", "filter_source": "act"})
    assert response.status_code == 200


def test_query_scrubs_question(monkeypatch):
    seen = []

    class _CapturingEmbeddings(FakeEmbeddings):
        def embed_query(self, text):
            seen.append(text)
            return super().embed_query(text)

    import src.ask.service as ask_service

    monkeypatch.setattr(ask_service, "hybrid_search", _real_embedding_search)
    deps = AppDependencies(
        engine=_FakeEngine(),
        embeddings=_CapturingEmbeddings(),
        llm=FakeChatModel(),
        reranker=_FakeReranker(),
        settings=Settings(admin_token=ADMIN_TOKEN),
    )
    with TestClient(create_app(deps), headers=ADMIN_HEADERS) as client:
        r = client.post("/query", json={"question": "My PAN ABCDE1234F, is TDS due?"})
    assert r.status_code == 200
    assert seen and all("ABCDE1234F" not in t for t in seen)
    assert any("[PAN]" in t for t in seen)


def _real_embedding_search(engine, embeddings, query, *, top_k, top_n, filters=None, as_of=None):
    embeddings.embed_query(query)  # what the real hybrid_search does first
    return []


def test_query_requires_admin_token(monkeypatch):
    with _make_client(monkeypatch) as client:
        body = {"question": "What is GST?"}
        assert client.post("/query", json=body, headers={"Authorization": ""}).status_code == 401
        assert client.post("/query", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.post("/query", json=body).status_code == 200


def test_query_disabled_when_admin_token_unset(monkeypatch):
    deps = AppDependencies(
        engine=_FakeEngine(),
        embeddings=FakeEmbeddings(),
        llm=FakeChatModel(),
        reranker=_FakeReranker(),
        settings=Settings(admin_token=None),
    )
    with TestClient(create_app(deps)) as client:
        r = client.post("/query", json={"question": "What is GST?"}, headers=ADMIN_HEADERS)
    assert r.status_code == 403
