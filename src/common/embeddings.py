"""The one place the Gemini embeddings client gets built.

Every caller (the API, the indexer, the benchmark) must produce vectors of
exactly `settings.embedding_dim` dimensions, because that's the width of
the `documents.embedding` VECTOR(...) column. `gemini-embedding-001`
defaults to 3072 dimensions, which is both wider than the column and past
pgvector's 2000-dimension limit for HNSW indexes, so the reduced size has
to be requested explicitly. Building the client here keeps that setting in
one place instead of three that can drift apart.
"""

from __future__ import annotations

from langchain_core.embeddings import Embeddings

from src.config import Settings


def build_embeddings(settings: Settings) -> Embeddings:
    # Imported lazily so modules that only need the Embeddings type don't
    # pull in the Google client library.
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model=settings.embedding_model,
        google_api_key=settings.google_api_key,
        output_dimensionality=settings.embedding_dim,
    )
