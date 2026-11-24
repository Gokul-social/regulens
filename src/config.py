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
    admin_token: str | None = None
    telegram_bot_token: str | None = None
    telegram_webhook_secret: str | None = None

    embedding_model: str = "models/gemini-embedding-001"
    chat_model: str = "gemini-3.8-flash"
    reranker_model: str = "BAAI/bge-reranker-base"
    embedding_dim: int = 768

    india_code_base_url: str = "https://indiacode.gov.in/server/api"

    vector_top_k: int = 20
    keyword_top_k: int = 20
    rrf_k: int = 60
    fusion_top_n: int = 15
    final_top_n: int = 5

    ask_daily_limit: int = 20


def get_settings() -> Settings:
    return Settings()
