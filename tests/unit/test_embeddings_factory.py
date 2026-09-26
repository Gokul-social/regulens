from src.common.embeddings import build_embeddings
from src.config import Settings


def test_build_embeddings_requests_the_database_column_width():
    # The documents.embedding column is VECTOR(embedding_dim). If the client
    # isn't told to reduce its output to match, gemini-embedding-001 returns
    # 3072-dimension vectors and every insert fails. Constructing the client
    # makes no network call, so a dummy key is fine here.
    settings = Settings(google_api_key="dummy-key", embedding_dim=768)

    embeddings = build_embeddings(settings)

    assert embeddings.output_dimensionality == 768
    assert embeddings.model == settings.embedding_model


def test_default_embedding_model_is_not_the_retired_one(monkeypatch):
    # text-embedding-004 was retired by Google; calls to it return 404.
    # Check the code's own default, ignoring any local .env or environment
    # variable (either of which can still pin the old model name).
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    assert Settings(_env_file=None).embedding_model != "models/text-embedding-004"
