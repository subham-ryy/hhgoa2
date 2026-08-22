"""
src/config.py
Central configuration loaded from .env via pydantic-settings.
Import `settings` anywhere you need a config value.
"""
from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API Keys ---
    sarvam_api_key: str = Field(default="", alias="SARVAM_API_KEY")
    google_api_key: str = Field(default="", alias="GOOGLE_API_KEY")
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    @property
    def effective_google_api_key(self) -> str:
        return self.google_api_key or self.gemini_api_key

    # --- Qdrant ---
    qdrant_host: str = Field(default="localhost", alias="QDRANT_HOST")
    qdrant_port: int = Field(default=6333, alias="QDRANT_PORT")
    qdrant_grpc_port: int = Field(default=6334, alias="QDRANT_GRPC_PORT")

    # --- Models ---
    embedding_model_name: str = Field(
        default="BAAI/bge-m3", alias="EMBEDDING_MODEL_NAME"
    )
    reranker_model_name: str = Field(
        default="BAAI/bge-reranker-v2-m3", alias="RERANKER_MODEL_NAME"
    )

    # --- Runtime ---
    device: str = Field(default="cpu", alias="DEVICE")
    batch_size: int = Field(default=16, alias="BATCH_SIZE")

    @property
    def effective_device(self) -> str:
        """Return DEVICE from .env but fall back to CPU if CUDA unavailable."""
        if self.device.lower() == "cuda":
            try:
                import torch
                if not torch.cuda.is_available():
                    print("[Config] CUDA requested but not available — falling back to CPU.")
                    return "cpu"
            except ImportError:
                return "cpu"
        return self.device.lower()


# Singleton — `from src.config import settings` everywhere
settings = Settings()
