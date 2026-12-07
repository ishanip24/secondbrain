"""Centralised configuration loaded from environment variables / .env."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"


class Settings(BaseSettings):
    """Runtime configuration. Reads from `.env` at the project root."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Secrets -----------------------------------------------------------
    openai_api_key: str = Field(default="")
    youtube_api_key: str = Field(default="")

    # --- Qdrant ------------------------------------------------------------
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "secondbrain_chunks"

    # --- Phoenix / Observability ------------------------------------------
    phoenix_collector_endpoint: str = "http://localhost:6006"
    phoenix_project_name: str = "secondbrain"

    # --- Models ------------------------------------------------------------
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536  # for text-embedding-3-small
    llm_fast_model: str = "gpt-4o-mini"
    llm_synth_model: str = "gpt-4o"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    sparse_model: str = "Qdrant/bm25"

    # --- Retrieval ---------------------------------------------------------
    top_k_retrieve: int = 20
    top_k_rerank: int = 5
    min_relevant_chunks: int = 2
    max_retries: int = 2

    # --- Chunking ----------------------------------------------------------
    target_chunk_seconds: int = 60
    overlap_seconds: int = 15


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


# Ensure data dirs exist on import (safe no-op if present).
TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)
