"""Central runtime configuration, read from the environment / .env file.
Every module that needs a tunable value (model name, index sizes, DB URL)
imports Settings from here instead of reading os.environ directly, so tests
can construct a Settings() with overrides without touching env vars."""

from __future__ import annotations

from pydantic import Field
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
    # Comma-separated, tried in order after chat_model when it is overloaded.
    # Empty entries and repeats of chat_model are ignored.
    # The default lists both main models so the chain has a real fallback
    # whichever one is CHAT_MODEL, then a lite model: on 2026-11-26 every
    # flash/hydrogen model returned 503 "high demand" while flash-lite answered.
    chat_fallback_models: str = "gemini-3.8-flash,gemini-4-hydrogen,gemini-3.5-flash-lite"
    llm_retry_attempts: int = Field(2, ge=1)  # per model, including the first attempt
    llm_retry_wait_s: float = Field(2.0, ge=0)  # base backoff; exponential with jitter, capped at 10 s
    llm_timeout_s: float = Field(60.0, gt=0)  # per request
    reranker_model: str = "BAAI/bge-reranker-base"
    # Off by default: the cross-encoder lowered MRR from 0.937 to 0.746 on the
    # realistic benchmark (evals/india_benchmark_results.md).
    rerank_enabled: bool = False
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
